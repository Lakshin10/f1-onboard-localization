"""v57: dense alignment of a clip against MANY other laps (SeqSLAM-style thumbnails + local DTW).

For a query clip (seen circuit) and every training clip of OTHER laps covering the same stretch (+-150 m of the
current estimate; same-lap clips with identical frames are left to efm.py):
  1. frame cost = squared difference of tiny normalised thumbnails (query 10 fps x reference 50 fps), z-scored per
     query frame over the reference frames (SeqSLAM contrast normalisation). Variants: 'int' (brightness), 'grad'
     (edge magnitude = track structure), 'both' (sum).
  2. local alignment (Smith-Waterman style DTW): each 0.1 s query step advances the reference by 4/5/6 frames
     (speed ratio 0.8-1.2); reward = -z - tau; free start/end on both sides; best path = the matched stretch.
  3. a reference is kept if its path covers >= 1.5 s with mean reward >= --min_gain; every matched query frame gets a
     position from that reference's telemetry.
  4. per query frame: median over references (needs >= --min_refs); outside the matched part: learned-distance
     extrapolation (slope fitted when the matched part spans >= 60 m). Start / end / path (map centreline).
eval: grouped-validation clips (pool = all other training clips); variant x rule per (n_refs, coverage) bucket.
test: seen-routed test clips of --rows, skipping clips that efm (v56) or the shared-end rule (v55) already fixed.
"""
import argparse
import json
import os
import pickle
import time
import multiprocessing as mp

import numpy as np
import pandas as pd

from f1common import PATH_FRACS, SUB_COLS, nfc, score_predictions, true_path_points
from speed_span import speed_curve

G = {}
TW, TH = 40, 15


def feats(raw, variant):
    x = raw.astype(np.float32)
    out = []
    if variant in ("int", "both"):
        i = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1.0)
        out.append(i)
    if variant in ("grad", "both"):
        im = x.reshape(-1, TH, TW)
        gx = np.diff(im, axis=2)[:, :-1, :]; gy = np.diff(im, axis=1)[:, :, :-1]
        g = np.sqrt(gx ** 2 + gy ** 2).reshape(len(x), -1)
        g = (g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1.0)
        out.append(g)
    return np.concatenate(out, 1)


def load_raw(cid):
    f = os.path.join(G["thumb_dir"], cid + ".npy")
    return np.load(f) if os.path.exists(f) else None


def local_dtw(R, steps=(4, 5, 6)):
    """R: reward (n_q, n_r). Returns best path [(i, j)] of a local alignment, its total reward."""
    nq, nr = R.shape
    S = np.zeros((nq, nr), np.float32); B = np.zeros((nq, nr), np.int8)
    S[0] = np.maximum(R[0], 0)
    for i in range(1, nq):
        best = np.full(nr, -np.inf, np.float32); arg = np.zeros(nr, np.int8)
        for k, d in enumerate(steps):
            cand = np.full(nr, -np.inf, np.float32); cand[d:] = S[i - 1, :-d]
            m = cand > best; best[m] = cand[m]; arg[m] = k
        best = np.maximum(best, 0)
        S[i] = best + R[i]; B[i] = arg
        S[i] = np.maximum(S[i], 0)
    i, j = np.unravel_index(np.argmax(S), S.shape); tot = float(S[i, j])
    path = []
    while i >= 0 and j >= 0 and S[i, j] > 0:
        path.append((i, j))
        d = steps[B[i, j]]; i -= 1; j -= d
    return path[::-1], tot


def query(cid):
    var = G["variant"]
    r = G["rows"].loc[cid]; t = nfc(r.track); geo = G["geom"].get(t); C = G["cands"].get(t)
    raw = load_raw(cid)
    if geo is None or C is None or raw is None:
        return cid, None
    Qr = raw[::5] if G["q_is_50fps"] else raw
    Q = feats(Qr, var); Qi = feats(Qr, "int")
    nq = len(Q); tq = np.arange(nq) * 0.1
    if nq < 20:
        return cid, None
    s0p, s1p = geo.frac_to_s(r.fraction_start), geo.frac_to_s(r.fraction_end)
    idx = np.where((C["s0"] < s1p + 150) & (C["s1"] > s0p - 150) & (C["ids"] != cid))[0]
    if len(idx) > G["max_refs"]:
        ov = np.minimum(C["s1"][idx], s1p) - np.maximum(C["s0"][idx], s0p)
        idx = idx[np.argsort(-ov)[: G["max_refs"]]]
    est = []
    q2 = (Q ** 2).sum(1); qi2 = (Qi ** 2).sum(1)
    for j in idx:
        c = C["ids"][j]
        xr = load_raw(c)
        if xr is None or len(xr) < 30:
            continue
        Xi = feats(xr, "int")
        di = (qi2[:, None] + (Xi ** 2).sum(1)[None] - 2 * Qi @ Xi.T) / Qi.shape[1]
        if (di.min(1) < G["thr_same"]).sum() >= 4:
            continue                                   # same lap: efm's job
        X = Xi if var == "int" else feats(xr, var)
        d = (q2[:, None] + (X ** 2).sum(1)[None] - 2 * Q @ X.T) / Q.shape[1]
        z = (d - d.mean(1, keepdims=True)) / (d.std(1, keepdims=True) + 1e-6)
        path, tot = local_dtw(-z - G["tau"])
        if len(path) < 15 or tot / len(path) < G["min_gain"]:
            continue
        tel = G["tel"][c]; pi = np.array([p[0] for p in path]); pj = np.array([p[1] for p in path]) / 50.0
        s = geo.frac_to_s(np.interp(pj, tel[0], tel[1]))
        est.append((pi, s, tot / len(path)))
    if len(est) < G["min_refs"]:
        return cid, None
    P = np.full((len(est), nq), np.nan)
    for k, (pi, s, g) in enumerate(est):
        P[k, pi] = s
    with np.errstate(all="ignore"):
        n_at = np.isfinite(P).sum(0); med = np.nanmedian(P, 0)
        mad = np.nanmedian(np.abs(P - med[None]), 0)
    cov = n_at >= G["min_refs"]
    med[~cov] = np.nan
    if cov.sum() < 10:
        return cid, None
    sc = speed_curve(G["yaw_dir"], cid)
    if sc is None:
        return cid, None
    tt, cum, _ = sc; durq = G["dur"][cid]
    cg = np.interp(tq, tt, cum); ti = np.where(cov)[0]
    if med[ti[-1]] - med[ti[0]] >= 60 and cg[ti[-1]] - cg[ti[0]] > 1:
        w = 1.0 / (mad[ti] + 2.0)
        k = float(np.clip(np.polyfit(cg[ti], med[ti], 1, w=w)[0], 0.9, 1.1))
    else:
        k = 1.0
    # robust line through the matched part (handles a few bad frames), anchored on the learned distance
    off = np.median(med[ti] - k * cg[ti])
    s_line = off + k * cg
    s_t = np.where(cov & (np.abs(med - s_line) < 15), med, np.nan)
    good = np.isfinite(s_t)
    if good.sum() < 10:
        return cid, None
    gi = np.where(good)[0]
    s_t[:gi[0]] = s_t[gi[0]] - k * (cg[gi[0]] - cg[:gi[0]])
    s_t[gi[-1] + 1:] = s_t[gi[-1]] + k * (cg[gi[-1] + 1:] - cg[gi[-1]])
    gap = ~np.isfinite(s_t)
    if gap.any():
        s_t[gap] = np.interp(cg[gap], cg[~gap], s_t[~gap])
    s_start = s_t[0] - k * cg[0]
    s_end = s_t[-1] + k * (np.interp(durq, tt, cum) - cg[-1])
    sp = np.interp(PATH_FRACS * durq, tq, s_t)
    xp, yp = geo.xy_at(np.clip(sp, 0, geo.L))
    row = dict(clip_id=cid, track=r.track, fraction_start=float(np.clip(geo.s_to_frac(np.clip(s_start, 0, geo.L)), 0, 1)),
               fraction_end=float(np.clip(geo.s_to_frac(np.clip(s_end, 0, geo.L)), 0, 1)),
               **{f"x{i+1}": float(xp[i]) for i in range(6)}, **{f"y{i+1}": float(yp[i]) for i in range(6)})
    info = dict(n_refs=len(est), cov=float(good.mean()), mad=float(np.nanmedian(mad[gi])), gain=float(np.mean([e[2] for e in est])))
    return cid, (row, info)


def bucket(i):
    a = "r5+" if i["n_refs"] >= 5 else "r2-4"
    b = "cov50+" if i["cov"] >= 0.5 else "cov<50"
    return f"{a}_{b}"


def run(rows_ids, workers):
    res = {}; t0 = time.time()
    with mp.get_context("fork").Pool(workers) as p:
        for i, (cid, out) in enumerate(p.imap_unordered(query, rows_ids, chunksize=4)):
            if out is not None:
                res[cid] = out
            if (i + 1) % 500 == 0:
                print(f"  [{G['variant']}] {i+1}/{len(rows_ids)}  aligned {len(res)}  {(time.time()-t0)/60:.1f} min", flush=True)
    E = pd.DataFrame([v[0] for v in res.values()]).set_index("clip_id") if res else pd.DataFrame()
    I = pd.DataFrame.from_dict({c: v[1] for c, v in res.items()}, orient="index")
    if len(I):
        I["bucket"] = [bucket(x) for x in I.to_dict("records")]
    return E, I


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "test"], required=True)
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--thumb_dir", default="../feats/thumbs")
    ap.add_argument("--priors", default="../feats/priors_full.pkl")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--yaw_dir", required=True)
    ap.add_argument("--val_ids", default="../data/val_grp_ids.txt")
    ap.add_argument("--exclude_tracks", default="2025_hungarian,2025_canadian,2025_austrian")
    ap.add_argument("--efm_rule", default="../feats/efm_rule.json", help="for the same-lap threshold")
    ap.add_argument("--variants", default="int,grad,both")
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--min_gain", type=float, default=0.4)
    ap.add_argument("--min_refs", type=int, default=2)
    ap.add_argument("--max_refs", type=int, default=40)
    ap.add_argument("--n_val", type=int, default=1500, help="validation clips used to choose the variant")
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--rule", default=None)
    ap.add_argument("--rule_out", default="../feats/dtw_rule.json")
    ap.add_argument("--skip_from", default="", help="test: base,changed csv pair 'a.csv:b.csv' - rows that differ are skipped")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    pri = pickle.load(open(a.priors, "rb"))
    G.update(geom={nfc(t): r["geom"] for t, r in pri["tracks"].items()}, thumb_dir=a.thumb_dir, yaw_dir=a.yaw_dir,
             tau=a.tau, min_gain=a.min_gain, min_refs=a.min_refs, max_refs=a.max_refs)
    G["thr_same"] = json.load(open(a.efm_rule))["thr"] if os.path.exists(a.efm_rule) else 0.02
    tr = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc)
    rows = pd.read_csv(a.rows, encoding="utf-8").set_index("clip_id"); rows["track"] = rows.track.map(nfc)
    hold = set(nfc(t) for t in a.exclude_tracks.split(",") if t)
    if a.mode == "eval":
        val = set(l.strip() for l in open(a.val_ids) if l.strip())
        rows = rows[rows.index.isin(val) & ~rows.track.isin(hold)]; G["q_is_50fps"] = True
    else:
        rows = rows[rows.track.isin(set(tr.track))]; G["q_is_50fps"] = False
    G["rows"] = rows
    tr = tr[tr.clip_id.map(lambda c: os.path.exists(os.path.join(a.thumb_dir, c + ".npy")))]
    G["dur"] = tr.set_index("clip_id").duration_s.to_dict()
    if a.mode == "test":
        import cv2, glob
        for f in glob.glob(f"{a.data_dir}/validation/**/*.mp4", recursive=True):
            c = os.path.basename(f)[:-4]
            if c in rows.index:
                cap = cv2.VideoCapture(f); G["dur"][c] = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 50); cap.release()
    G["cands"] = {t: dict(ids=g.clip_id.to_numpy(), s0=G["geom"][t].frac_to_s(g.fraction_start.to_numpy()),
                          s1=G["geom"][t].frac_to_s(g.fraction_end.to_numpy())) for t, g in tr.groupby("track")}
    tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction"])
    G["tel"] = {c: (g.t_s.to_numpy(), g.track_fraction.to_numpy()) for c, g in tel.groupby("clip_id")}
    Ld = {t: g.L for t, g in G["geom"].items()}
    print(f"[dtw] {a.mode}: {len(rows)} query clips; same-lap threshold {G['thr_same']:.4f}  ({(time.time()-t0)/60:.1f} min)", flush=True)
    if a.mode == "eval":
        ids = [c for c in rows.index if c in G["dur"]]
        truth = tr.set_index("clip_id").loc[ids]
        telx = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
        telx = telx[telx.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
        tps = {c: true_path_points(telx.get_group(c), truth.loc[c, "duration_s"]) for c in ids}
        base = score_predictions(rows.loc[ids], truth, Ld, tps)
        sub = list(pd.Series(ids).sample(min(a.n_val, len(ids)), random_state=0))
        best = None
        for var in a.variants.split(","):
            G["variant"] = var
            E, I = run(sub, a.workers)
            if not len(E):
                print(f"[dtw] {var}: nothing aligned"); continue
            mod = rows.copy(); mod.loc[E.index, E.columns] = E.values
            new = score_predictions(mod.loc[sub], truth.loc[sub], Ld, {c: tps[c] for c in sub})
            B = base.loc[sub]
            print(f"\n==== variant {var}: aligned {len(E)} of {len(sub)} ({100*len(E)/len(sub):.1f}%), refs per clip {I.n_refs.mean():.1f}, "
                  f"coverage {I['cov'].mean()*100:.0f}% ====")
            rule = {}
            for bk in sorted(I.bucket.unique()):
                cs = [c for c in I.index[I.bucket == bk]]
                b_, n_ = B.loc[cs], new.loc[cs]; ok = b_.track_ok & n_.track_ok
                print(f"  {bk:14s} {len(cs):5d}: score {b_.score.mean():.4f} -> {n_.score.mean():.4f}; start err med {b_.e_start_m[ok].median():.1f} -> "
                      f"{n_.e_start_m[ok].median():.1f} m (mean {b_.e_start_m[ok].mean():.1f} -> {n_.e_start_m[ok].mean():.1f}); span err med "
                      f"{b_.e_span_m[ok].median():.1f} -> {n_.e_span_m[ok].median():.1f}; s_path {b_.s_path[ok].mean():.4f} -> {n_.s_path[ok].mean():.4f}")
                rule[bk] = bool(n_.score.mean() > b_.score.mean() + 0.002)
            use = [c for c in I.index if rule.get(I.loc[c, "bucket"], False)]
            m2 = rows.copy(); m2.loc[use, E.columns] = E.loc[use].values
            fin = score_predictions(m2.loc[sub], truth.loc[sub], Ld, {c: tps[c] for c in sub})
            gain = fin.score.mean() - B.score.mean()
            print(f"  rule {rule}: subset {B.score.mean():.4f} -> {fin.score.mean():.4f} ({gain:+.4f})")
            if best is None or gain > best[1]:
                best = (var, gain, rule)
        json.dump(dict(variant=best[0], gain=best[1], rule=best[2]), open(a.rule_out, "w"))
        print(f"\n[dtw] best variant {best[0]}: {best[1]:+.4f} on the validation subset  ({(time.time()-t0)/60:.1f} min)")
        return
    rj = json.load(open(a.rule)); G["variant"] = rj["variant"]
    skip = set()
    if a.skip_from:
        p0, p1 = a.skip_from.split(":")
        A0 = pd.read_csv(p0, encoding="utf-8").set_index("clip_id"); A1 = pd.read_csv(p1, encoding="utf-8").set_index("clip_id").reindex(A0.index)
        skip = set(A0.index[(A0.fraction_start - A1.fraction_start).abs() > 1e-9])
    # rows whose path points are not on the map (exact telemetry-frame rows from the shared-end rule) are skipped too
    def off_map(r):
        geo = G["geom"].get(nfc(r.track))
        if geo is None:
            return False
        d = np.min((geo.x - r.x1) ** 2 + (geo.y - r.y1) ** 2)
        return d > 200 ** 2
    skip |= {c for c, r in rows.iterrows() if off_map(r)}
    q = [c for c in rows.index if c not in skip and c in G["dur"]]
    print(f"[dtw] test: {len(q)} clips to align ({len(skip)} skipped: fixed by efm / shared-end labels)", flush=True)
    E, I = run(q, a.workers)
    use = [c for c in I.index if rj["rule"].get(I.loc[c, "bucket"], False)] if len(I) else []
    S = pd.read_csv(a.rows, encoding="utf-8").set_index("clip_id")
    old = S.loc[use].copy(); S.loc[use, E.columns] = E.loc[use].values
    S.reset_index()[SUB_COLS].to_csv(a.out, index=False, encoding="utf-8")
    mv = (S.loc[use].fraction_start - old.fraction_start).abs() * old.track.map(lambda t: Ld.get(nfc(t), 5000))
    print(f"[dtw] replaced {len(use)} rows ({I.loc[use].bucket.value_counts().to_dict() if use else {}}); start moved median "
          f"{mv.median():.1f} m, > 20 m {(mv > 20).mean()*100:.1f}% -> {a.out}  ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
