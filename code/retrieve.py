"""Appearance retrieval: track + lap position from nearest training frames.

Every training frame has a known track and arc length s (from telemetry).
For a query clip with frames at times t_k:
  track : similarity-weighted vote of the top-K neighbours of every frame
  start : each neighbour (s_j on the chosen track) implies a start
          s0 = T^-1(T(s_j) - t_k), with T the track's cumulative-time profile;
          take the weighted mode, then a local weighted median
  speed : scale a = median (T(s_j) - T(s0)) / t_k  (clipped)
  end/path from the speed profile, as in match.py.
Clips whose retrieval confidence is below --unknown_thr are treated as
"not one of the seen circuits" and take their row from --fallback_csv
(yaw matching restricted to the held-out circuits).

  eval: python retrieve.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl \
          --bank ../feats/emb_train.npz --ids ../data/val_ids.txt \
          --exclude_bank_tracks 2025_hungarian,2025_canadian,2025_austrian --out ../feats/ret_val.csv
  test: python retrieve.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl \
          --bank ../feats/emb_train.npz --query ../feats/emb_validation.npz \
          --unknown_thr X --fallback_csv ../subs/sub_heldout.csv --out ../subs/sub_retrieval_v2.csv
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from speed_span import speed_curve
from f1common import (PATH_FRACS, SUB_COLS, check_submission, nfc, score_predictions,
                      summarize_scores, true_path_points)


def load_emb(spec):
    """spec: one npz, a comma list, or a glob. Shards are concatenated."""
    import glob as _g
    files = []
    for part in spec.split(","):
        files += sorted(_g.glob(part)) if any(ch in part for ch in "*?[") else [part]
    embs, clip, t, clips, dur, off = [], [], [], [], [], 0
    for f in files:
        z = np.load(f, allow_pickle=False)
        embs.append(z["emb"]); clip.append(z["clip"] + off); t.append(z["t"])
        clips.append(z["clips"].astype(str)); dur.append(z["dur"]); off += len(z["clips"])
    print(f"[ret] loaded {len(files)} embedding file(s) from {spec}", flush=True)
    return dict(emb=np.concatenate(embs), clip=np.concatenate(clip), t=np.concatenate(t),
                clips=np.concatenate(clips), dur=np.concatenate(dur))


def track_tables(priors):
    out = {}
    for t, rec in priors["tracks"].items():
        g = rec["geom"]
        v = rec["v_emp"] if rec["v_emp"] is not None else rec["v_sim"]
        v = np.maximum(v, 5.0)
        T = np.concatenate([[0.0], np.cumsum(np.diff(g.s) / (0.5 * (v[1:] + v[:-1])))])
        out[t] = dict(g=g, s=g.s, T=T, L=g.L)
    return out


def knn(Q, B, k, dev, chunk=2048):
    Bt = torch.from_numpy(B).to(dev, torch.float16 if dev == "cuda" else torch.float32)
    sims, idx = [], []
    for i in range(0, len(Q), chunk):
        q = torch.from_numpy(Q[i:i + chunk]).to(dev, Bt.dtype)
        s = q @ Bt.T
        v, j = torch.topk(s, k, dim=1)
        sims.append(v.float().cpu().numpy()); idx.append(j.cpu().numpy())
    return np.concatenate(sims), np.concatenate(idx)


def _vote(vals, w, L, bin_m=4.0):
    nb = int(np.ceil(L / bin_m))
    h = np.bincount(np.clip((vals / bin_m).astype(int), 0, nb - 1), weights=w, minlength=nb)
    h = np.convolve(h, np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2), mode="same")
    mode = (np.argmax(h) + 0.5) * bin_m
    near = np.abs(vals - mode) < 30
    if not near.any():
        return mode, float(h.max() / max(h.sum(), 1e-9))
    order = np.argsort(vals[near]); cw = np.cumsum(w[near][order])
    return vals[near][order][np.searchsorted(cw, cw[-1] / 2)], float(h.max() / max(h.sum(), 1e-9))


def joint_fit(T, s, L, Tn, t_nb, w_nb, dur, a_lo=0.85, a_hi=1.15, na=61, bin_m=4.0, inl_s=0.25, D=None, sig=None):
    """Whole-clip alignment: every neighbour (s_j at query time t_k) says
    T(s_j) = T0 + a * t_k. 2-D Hough vote over (start s0, speed scale a), then a
    weighted least-squares line fit (T0, a) on the inliers (|residual| < inl_s
    seconds). Start and end come from ONE consistent line, so a few look-alike
    frames cannot move them independently."""
    alphas = np.linspace(a_lo, a_hi, na)
    nb = int(np.ceil(L / bin_m))
    T0c = Tn[None, :] - alphas[:, None] * t_nb[None, :]          # (na, n)
    okc = (T0c >= 0) & (T0c + alphas[:, None] * dur <= T[-1])
    if not okc.any():
        return None
    s0c = np.interp(np.where(okc, T0c, 0.0), T, s)
    bins = np.clip((s0c / bin_m).astype(int), 0, nb - 1)
    H = np.zeros((na, nb))
    np.add.at(H, (np.repeat(np.arange(na), len(Tn)).reshape(okc.shape)[okc], bins[okc]),
              np.broadcast_to(w_nb, okc.shape)[okc])
    ker_s = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
    ker_a = np.exp(-0.5 * (np.arange(-4, 5) / 2.0) ** 2)
    H = np.apply_along_axis(lambda r: np.convolve(r, ker_s, mode="same"), 1, H)
    H = np.apply_along_axis(lambda c: np.convolve(c, ker_a, mode="same"), 0, H)
    if D is not None and sig:
        # learned-speed prior: the distance a cell (s0, a) implies over the clip should match D
        s0b = (np.arange(nb) + 0.5) * bin_m
        T0b = np.interp(s0b, s, T)
        Te = T0b[None, :] + alphas[:, None] * dur
        Dp = np.interp(np.minimum(Te, T[-1]), T, s) - s0b[None, :]
        H = H * np.exp(-0.5 * (np.log(np.maximum(Dp, 1.0) / max(D, 1.0)) / sig) ** 2) * (Te <= T[-1])
        if H.max() <= 0:
            return None
    ia, ib = np.unravel_index(np.argmax(H), H.shape)
    a0 = alphas[ia]; T00 = np.interp((ib + 0.5) * bin_m, s, T)
    # refine: weighted LS on inliers, two passes
    T0, a = T00, a0
    for _ in range(2):
        r = Tn - T0 - a * t_nb
        inl = np.abs(r) < inl_s
        if inl.sum() < 3:
            break
        w = w_nb[inl]; x = t_nb[inl]; y = Tn[inl]
        sw = w.sum(); xm = (w * x).sum() / sw; ym = (w * y).sum() / sw
        vx = (w * (x - xm) ** 2).sum() / sw
        if vx > 1.0:  # enough time spread to fit a slope
            a = float(np.clip((w * (x - xm) * (y - ym)).sum() / sw / vx, a_lo, a_hi))
        T0 = ym - a * xm
    T0 = float(np.clip(T0, 0.0, T[-1]))
    return T0, float(a)


def speed_fit(s_nb, t_nb, w_nb, tt, cum, dur, L, c_lo=0.9, c_hi=1.1, nc=41, bin_m=4.0, inl_m=15.0):
    """Align the clip's learned cumulative distance to the neighbours: s_j = s0 + c * cum(t_k).
    2-D Hough over (s0, c), then weighted LS on inliers (|residual| < inl_m metres)."""
    C = np.interp(t_nb, tt, cum); Dt = float(np.interp(dur, tt, cum))
    cs = np.linspace(c_lo, c_hi, nc)
    s0c = s_nb[None, :] - cs[:, None] * C[None, :]
    okc = (s0c >= 0) & (s0c + cs[:, None] * Dt <= L)
    if not okc.any():
        return None
    nb = int(np.ceil(L / bin_m))
    bins = np.clip((np.where(okc, s0c, 0) / bin_m).astype(int), 0, nb - 1)
    H = np.zeros((nc, nb))
    np.add.at(H, (np.repeat(np.arange(nc), len(s_nb)).reshape(okc.shape)[okc], bins[okc]), np.broadcast_to(w_nb, okc.shape)[okc])
    ker_s = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2); ker_c = np.exp(-0.5 * (np.arange(-3, 4) / 1.5) ** 2)
    H = np.apply_along_axis(lambda r: np.convolve(r, ker_s, mode="same"), 1, H)
    H = np.apply_along_axis(lambda c: np.convolve(c, ker_c, mode="same"), 0, H)
    ic, ib = np.unravel_index(np.argmax(H), H.shape)
    c, s0 = cs[ic], (ib + 0.5) * bin_m
    for _ in range(2):
        r = s_nb - s0 - c * C
        inl = np.abs(r) < inl_m
        if inl.sum() < 3:
            break
        w = w_nb[inl]; x = C[inl]; y = s_nb[inl]
        sw = w.sum(); xm = (w * x).sum() / sw; ym = (w * y).sum() / sw
        vx = (w * (x - xm) ** 2).sum() / sw
        if vx > 400.0:  # > 20 m spread of travelled distance
            c = float(np.clip((w * (x - xm) * (y - ym)).sum() / sw / vx, c_lo, c_hi))
        s0 = ym - c * xm
    return float(np.clip(s0, 0.0, L)), float(c)


def locate(trk, s_nb, t_nb, w_nb, dur, end_mode="profile", sc=None, sigmas=(), sv_inls=(), sv_ws=()):
    """Start from votes s0 = T^-1(T(s_j) - t_k); end either from the speed
    profile (profile), from votes s_end = T^-1(T(s_j) + dur - t_k) (vote), or
    the mean of both (avg). Mode 'joint' fits start and speed scale together
    (joint_fit) and has its own start."""
    T, s, L = trk["T"], trk["s"], trk["L"]
    Tn = np.interp(s_nb, s, T)
    ok = Tn - t_nb >= 0
    if ok.sum() == 0:
        return None
    s0, peak = _vote(np.interp(Tn[ok] - t_nb[ok], T, s), w_nb[ok], L)
    T0 = np.interp(s0, s, T)
    late = (t_nb > 1.0) & ok
    alpha = 1.0
    if late.sum() >= 3:
        al = (Tn[late] - T0) / t_nb[late]
        good = (al > 0.8) & (al < 1.25)
        if good.sum() >= 3:
            o = np.argsort(al[good]); cw2 = np.cumsum(w_nb[late][good][o])
            alpha = float(np.clip(al[good][o][np.searchsorted(cw2, cw2[-1] / 2)], 0.9, 1.1))
    s_end_prof = np.interp(min(T0 + alpha * dur, T[-1]), T, s)
    oke = Tn + (dur - t_nb) <= T[-1]
    s_end_vote = _vote(np.interp(Tn[oke] + dur - t_nb[oke], T, s), w_nb[oke], L)[0] if oke.sum() else s_end_prof
    if s_end_vote <= s0:
        s_end_vote = s_end_prof
    out = {}
    for mode, se in [("profile", s_end_prof), ("vote", s_end_vote), ("avg", 0.5 * (s_end_prof + s_end_vote))]:
        a_m = float(np.clip((np.interp(se, s, T) - T0) / max(dur, 1e-6), 0.75, 1.3)) if mode != "profile" else alpha
        s_path = np.interp(np.minimum(T0 + a_m * PATH_FRACS * dur, T[-1]), T, s)
        px, py = trk["g"].xy_at(s_path)
        out[mode] = (s0, se, px, py, a_m)
    jf = joint_fit(T, s, L, Tn, t_nb, w_nb, dur)
    if jf is None:
        out["joint"] = out["profile"]
    else:
        T0j, aj = jf
        s0j = float(np.interp(T0j, T, s))
        sej = float(np.interp(min(T0j + aj * dur, T[-1]), T, s))
        s_path = np.interp(np.minimum(T0j + aj * PATH_FRACS * dur, T[-1]), T, s)
        px, py = trk["g"].xy_at(s_path)
        out["joint"] = (s0j, sej, px, py, aj)
    if sc is not None:
        tt, cum, _ = sc
        D = float(np.interp(dur, tt, cum))
        for sg in sigmas:
            jp = joint_fit(T, s, L, Tn, t_nb, w_nb, dur, D=D, sig=sg)
            if jp is None:
                out[f"jointP{sg:g}"] = out["joint"]; continue
            T0j, aj = jp
            s0j = float(np.interp(T0j, T, s)); sej = float(np.interp(min(T0j + aj * dur, T[-1]), T, s))
            px, py = trk["g"].xy_at(np.interp(np.minimum(T0j + aj * PATH_FRACS * dur, T[-1]), T, s))
            out[f"jointP{sg:g}"] = (s0j, sej, px, py, aj)
        sf = speed_fit(s_nb, t_nb, w_nb, tt, cum, dur, L)
        if sf is None:
            out["svote"] = out["joint"]; out["svoteP"] = out["joint"]
        else:
            s0v, c = sf
            # start from the speed alignment; end and path from the profile timing at the joint fit's speed scale
            aj = out["joint"][4]; T0v = float(np.interp(s0v, s, T))
            sev = float(np.interp(min(T0v + aj * dur, T[-1]), T, s))
            px, py = trk["g"].xy_at(np.interp(np.minimum(T0v + aj * PATH_FRACS * dur, T[-1]), T, s))
            out["svote"] = (s0v, sev, px, py, aj)
            # average of the two starts (they fail on different clips)
            s0m = 0.5 * (s0v + out["joint"][0]); T0m = float(np.interp(s0m, s, T))
            sem = float(np.interp(min(T0m + aj * dur, T[-1]), T, s))
            px, py = trk["g"].xy_at(np.interp(np.minimum(T0m + aj * PATH_FRACS * dur, T[-1]), T, s))
            out["svoteP"] = (s0m, sem, px, py, aj)
        # grid: speed-alignment inlier width x weight of the speed start in the average
        for inl in sv_inls:
            sfi = sf if inl == 15 else speed_fit(s_nb, t_nb, w_nb, tt, cum, dur, L, inl_m=inl)
            for wv in sv_ws:
                key = f"sv{inl:g}w{wv:g}"
                if sfi is None:
                    out[key] = out["joint"]; continue
                aj = out["joint"][4]
                s0m = wv * sfi[0] + (1 - wv) * out["joint"][0]; T0m = float(np.interp(s0m, s, T))
                sem = float(np.interp(min(T0m + aj * dur, T[-1]), T, s))
                px, py = trk["g"].xy_at(np.interp(np.minimum(T0m + aj * PATH_FRACS * dur, T[-1]), T, s))
                out[key] = (s0m, sem, px, py, aj)
    return s0, out, peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "test"], required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--priors", required=True)
    ap.add_argument("--bank", required=True, help="emb_train.npz")
    ap.add_argument("--query", default=None, help="test: emb_validation.npz (eval uses the bank file)")
    ap.add_argument("--ids", default=None, help="eval: val clip ids (removed from the bank)")
    ap.add_argument("--exclude_bank_tracks", default="", help="eval: simulate unseen circuits")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--unknown_thr", type=float, default=None, help="threshold for --unknown_rule")
    ap.add_argument("--unknown_rule", choices=["share", "conf"], default="share",
                    help="share = track vote share (robust); conf = mean top-1 similarity")
    ap.add_argument("--end_mode", default="profile", help="profile|vote|avg|joint, and with --speed_dir jointP<sigma>|svote|svoteP")
    ap.add_argument("--speed_dir", default=None, help="learned-speed dir (yaw_*): adds modes jointP<sigma>, svote, svoteP")
    ap.add_argument("--speed_sigmas", default="0.03,0.05,0.08,0.12")
    ap.add_argument("--svote_inls", default="", help="grid of speed-alignment inlier widths (m), e.g. 8,15,25")
    ap.add_argument("--svote_ws", default="", help="grid of weights of the speed start vs the joint start, e.g. 0.3,0.5,0.7")
    ap.add_argument("--blend_w", type=float, default=0.75, help="eval: also score each mode after span = w*D + (1-w)*span")
    ap.add_argument("--fallback_csv", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    import pickle
    priors = pickle.load(open(a.priors, "rb"))
    trk = track_tables(priors)

    train = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8")
    train["track"] = train.track.map(nfc)
    c2t = dict(zip(train.clip_id, train.track))
    bank = load_emb(a.bank)
    bclips = bank["clips"].astype(str)
    bclip_of = bank["clip"]; bt = bank["t"]; bemb = bank["emb"]
    btrack_clip = np.array([c2t.get(c, "") for c in bclips])

    val_ids = set(l.strip() for l in open(a.ids) if l.strip()) if a.ids else set()
    excl = set(nfc(t) for t in a.exclude_bank_tracks.split(",") if t)
    keep_clip = np.array([(c not in val_ids) and (c2t.get(c, "") not in excl) and c in c2t for c in bclips])
    bm = keep_clip[bclip_of]

    print("[ret] labelling bank frames from telemetry ...", flush=True)
    tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction", "x_m", "y_m"])
    need = set(bclips[keep_clip]) | (val_ids if a.mode == "eval" else set())
    tel = tel[tel.clip_id.isin(need)].sort_values(["clip_id", "t_s"])
    telg = tel.groupby("clip_id")
    bs = np.full(len(bt), np.nan)
    for ci in np.where(keep_clip)[0]:
        c = bclips[ci]
        if c not in telg.groups:
            continue
        tc = telg.get_group(c)
        fr = np.where(bclip_of == ci)[0]
        f = np.interp(bt[fr], tc.t_s.to_numpy(), tc.track_fraction.to_numpy())
        bs[fr] = trk[c2t[c]]["g"].frac_to_s(f)
    bm &= np.isfinite(bs)
    B = bemb[bm]; B_track = btrack_clip[bclip_of[bm]]; B_s = bs[bm]
    tracks = sorted(set(B_track)); tix = {t: i for i, t in enumerate(tracks)}
    B_ti = np.array([tix[t] for t in B_track])
    print(f"[ret] bank: {len(B):,} frames from {keep_clip.sum():,} clips, {len(tracks)} tracks", flush=True)

    if a.mode == "eval":
        qclips = bclips; qclip_of = bclip_of; qt = bt; qemb = bemb
        qsel = np.isin(np.arange(len(bclips)), [i for i, c in enumerate(bclips) if c in val_ids])
        qdur = bank["dur"]
    else:
        q = load_emb(a.query)
        qclips = q["clips"].astype(str); qclip_of = q["clip"]; qt = q["t"]; qemb = q["emb"]
        qsel = np.ones(len(qclips), bool); qdur = q["dur"]
    fm = qsel[qclip_of]
    t0 = time.time()
    sims, idx = knn(qemb[fm].astype(np.float32), B.astype(np.float32), a.k, dev)
    print(f"[ret] kNN for {fm.sum():,} query frames in {time.time()-t0:.0f}s", flush=True)
    f_clip = qclip_of[fm]; f_t = qt[fm]

    rows_by_mode, diag = {}, []
    sigmas = [float(x) for x in a.speed_sigmas.split(",") if x] if a.speed_dir else []
    sv_inls = [float(x) for x in a.svote_inls.split(",") if x] if a.speed_dir else []
    sv_ws = [float(x) for x in a.svote_ws.split(",") if x] if a.speed_dir else []
    all_modes = ["profile", "vote", "avg", "joint"] + ([f"jointP{g:g}" for g in sigmas] + ["svote", "svoteP"] if a.speed_dir else []) \
        + [f"sv{i:g}w{w:g}" for i in sv_inls for w in sv_ws]
    curves = {}
    n_sc = 0
    order = np.argsort(f_clip, kind="stable")
    bounds = np.searchsorted(f_clip[order], np.unique(f_clip))
    ucl = np.unique(f_clip)
    for u, ci in enumerate(ucl):
        sl = order[bounds[u]: bounds[u + 1] if u + 1 < len(ucl) else len(order)]
        S = sims[sl]; I = idx[sl]; tk = f_t[sl]
        W = np.exp((S - S.max(1, keepdims=True)) / a.tau); W /= W.sum(1, keepdims=True)
        votes = np.bincount(B_ti[I].ravel(), weights=W.ravel(), minlength=len(tracks)) / len(sl)
        best = int(np.argmax(votes)); tname = tracks[best]
        conf = float(S[:, 0].mean()); share = float(votes[best])
        on = B_ti[I] == best
        cid = qclips[ci]
        scv = speed_curve(a.speed_dir, cid) if a.speed_dir else None
        loc = locate(trk[tname], B_s[I][on], np.repeat(tk, a.k).reshape(I.shape)[on], (W * S)[on], float(qdur[ci]),
                     sc=scv, sigmas=sigmas, sv_inls=sv_inls, sv_ws=sv_ws)
        n_sc += scv is not None
        g = trk[tname]["g"]
        if loc is None:
            L_ = trk[tname]["L"]
            s0, peak = 0.4 * L_, 0.0
            outs = {m: (s0, 0.45 * L_, np.arange(6.) * 10, np.zeros(6), 1.0) for m in all_modes}
        else:
            s0, outs, peak = loc
            for m in all_modes:
                outs.setdefault(m, outs["joint"])
        if scv is not None:
            curves[cid] = float(np.interp(scv[2], scv[0], scv[1]))
        for mode, (s0m, se, px, py, al) in outs.items():
            row = dict(clip_id=cid, track=tname, fraction_start=float(g.s_to_frac(s0m)), fraction_end=float(g.s_to_frac(se)))
            for k in range(6):
                row[f"x{k+1}"] = px[k]; row[f"y{k+1}"] = py[k]
            rows_by_mode.setdefault(mode, []).append(row)
        diag.append(dict(clip_id=cid, track=tname, conf=conf, share=share, peak=peak,
                         alpha=outs[a.end_mode][4], n_frames=len(sl)))
    if a.speed_dir:
        print(f"[ret] learned speed for {n_sc} of {len(ucl)} query clips ({a.speed_dir})", flush=True)
    preds_by_mode = {m: pd.DataFrame(r)[SUB_COLS] for m, r in rows_by_mode.items()}
    pred = preds_by_mode[a.end_mode]; dg = pd.DataFrame(diag)
    dg.to_csv(a.out.replace(".csv", "_diag.csv"), index=False, encoding="utf-8")

    if a.mode == "eval":
        truth = train.set_index("clip_id").loc[pred.clip_id]
        dg["true_track"] = truth.track.values
        dg["unseen"] = dg.true_track.isin(excl)
        if excl and dg.unseen.any() and (~dg.unseen).any():
            print("\n[ret] confidence (mean top-1 sim) by group:")
            print(dg.groupby("unseen")[["conf", "share"]].describe(percentiles=[.05, .5, .95]).round(3).T.to_string())
            thrs = {}
            for col in ("conf", "share"):
                best_thr, best_bacc = None, -1
                for thr in np.quantile(dg[col], np.linspace(0.01, 0.99, 197)):
                    tpr = (dg[col][dg.unseen] < thr).mean(); tnr = (dg[col][~dg.unseen] >= thr).mean()
                    if (tpr + tnr) / 2 > best_bacc:
                        best_bacc, best_thr = (tpr + tnr) / 2, float(thr)
                thrs[col] = best_thr
                print(f"[ret] best unknown threshold on {col}: {best_thr:.4f}  balanced acc {best_bacc:.3f}")
            json.dump({"unknown_thr": thrs["conf"], "conf": thrs["conf"], "share": thrs["share"]},
                      open(a.out.replace(".csv", "_thr.json"), "w"))
        lengths = {t: v["L"] for t, v in trk.items()}
        tps = {c: true_path_points(telg.get_group(c), truth.loc[c, "duration_s"]) for c in pred.clip_id}
        seen_ids = [c for c in pred.clip_id if truth.loc[c, "track"] not in excl]
        print("\n[ret] start/end estimate comparison on seen circuits (joint = start+speed fitted together):")
        mode_scores = {}
        for mode, pm in preds_by_mode.items():
            scm = score_predictions(pm.set_index("clip_id").loc[seen_ids], truth.loc[seen_ids], lengths, tps)
            ok = scm[scm.track_ok]
            print(f"  end_mode={mode:8s} start err median {ok.e_start_m.median():6.1f} m  mean {ok.e_start_m.mean():6.1f} m  "
                  f">100m {100*(ok.e_start_m > 100).mean():4.1f}%  "
                  f"span err median {ok.e_span_m.median():6.1f} m  mean {ok.e_span_m.mean():6.1f} m  "
                  f"path {100*ok.e_path.median():5.2f}%   s_span {ok.s_span.mean():.3f}  s_path {ok.s_path.mean():.3f}  "
                  f"score {scm.score.mean():.4f}")
            mode_scores[mode] = scm.score.mean()
            if a.speed_dir:
                pb = pm.set_index("clip_id").loc[seen_ids].copy()
                for c in pb.index:
                    if c in curves:
                        L_ = lengths[pb.at[c, "track"]]
                        sp = max(pb.at[c, "fraction_end"] - pb.at[c, "fraction_start"], 0) * L_
                        pb.at[c, "fraction_end"] = min(pb.at[c, "fraction_start"] + (a.blend_w * curves[c] + (1 - a.blend_w) * sp) / L_, 1.0)
                scb = score_predictions(pb, truth.loc[seen_ids], lengths, tps)
                okb = scb[scb.track_ok]
                print(f"      + span blend w={a.blend_w:g}: span err median {okb.e_span_m.median():6.1f} m  s_span {okb.s_span.mean():.3f}  "
                      f"score {scb.score.mean():.4f}")
                mode_scores[mode] = scb.score.mean()
        best_mode = max(mode_scores, key=mode_scores.get)
        print(f"[ret] best end_mode: {best_mode}")
        thr_file = a.out.replace(".csv", "_thr.json")
        meta = json.load(open(thr_file)) if os.path.exists(thr_file) else {}
        meta["end_mode"] = best_mode
        meta["mode_scores"] = {k: float(v) for k, v in mode_scores.items()}
        json.dump(meta, open(thr_file, "w"))
        sc = score_predictions(pred.set_index("clip_id"), truth, lengths, tps)
        sc.to_csv(a.out.replace(".csv", "_scores.csv"), encoding="utf-8")
        pred.to_csv(a.out, index=False, encoding="utf-8")
        seen = ~sc.track.isin(excl)
        summarize_scores(sc[seen], "retrieval, seen circuits")
        if excl:
            summarize_scores(sc[~seen], "retrieval, simulated unseen circuits (no fallback)")
    else:
        print("[ret] test-clip confidence / vote share quantiles:")
        print(dg[["conf", "share"]].quantile([.05, .1, .13, .2, .5, .9]).round(3).to_string())
        if a.unknown_thr is not None and a.fallback_csv:
            fb = pd.read_csv(a.fallback_csv, encoding="utf-8").set_index("clip_id")
            unk = dg.set_index("clip_id")[a.unknown_rule] < a.unknown_thr
            print(f"[ret] unknown rule: {a.unknown_rule} < {a.unknown_thr:.4f} -> {unk.mean()*100:.1f}% of test clips "
                  f"(3 of 23 circuits ~ 13% if clips are spread evenly)")
            pred = pred.set_index("clip_id")
            ids_unk = unk[unk].index
            miss = ids_unk.difference(fb.index)
            if len(miss):
                print(f"[ret] {len(miss)} unknown clips have no fallback row -> keep retrieval rows for them")
            ids_unk = ids_unk.intersection(fb.index)
            pred.loc[ids_unk, SUB_COLS[1:]] = fb.loc[ids_unk, SUB_COLS[1:]].values
            pred = pred.reset_index()
            print(f"[ret] {len(ids_unk)} clips below threshold -> held-out fallback")
        sample = pd.read_csv(f"{a.data_dir}/sample_submission.csv")
        pred = pred.set_index("clip_id").loc[sample.clip_id.astype(str)].reset_index()
        pred.to_csv(a.out, index=False, encoding="utf-8")
        print(f"[ret] predicted track counts:\n{pred.track.value_counts().to_string()}")
        check_submission(pred, sample.clip_id.astype(str).tolist())
        print(f"[done] wrote {a.out}")


if __name__ == "__main__":
    main()
