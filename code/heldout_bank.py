"""Held-out circuits: clips place each other (pseudo-labelled reference bank).

On a held-out circuit every clip already has a position from yaw/speed map
matching (heldout.py + match.py), but ~18% of them sit on the wrong part of the
lap (km-scale errors, mostly on straights where heading is flat). The other
clips of the same circuit overlap with them, so their frames, tagged with their
current lap positions, form a reference bank. For each clip:

  1. kNN of its frames among the OTHER clips of its circuit (DINOv2 frame
     embeddings, the same ones used for retrieval/clustering);
  2. every neighbour frame (clip j, time t_j) gives a timing T_j = T0_j + a_j t_j
     on the circuit's lap-sim profile; the joint fit of retrieve.py (Hough over
     start x speed scale + weighted LS) turns them into a candidate (T0', a');
  3. support = trust-weighted neighbour mass that agrees with a position
     (|residual| < --inl_s seconds); trust_j = support of clip j's own position;
  4. FLIP the clip to the candidate when it is > --flip_m away, has
     >= --ratio x the support of the current position, comes from >= --min_clips
     different clips, and does not make the heading fit much worse
     (mse_cand <= mse_cur + --yaw_tol deg^2); the speed scale is then
     re-estimated from the clip's own learned speed at the new place.
     With --refine also replace small (< flip_m) disagreements by the candidate.
  5. repeat --rounds times (synchronous updates).

eval: scores every round and both variants (flip only / flip + refine) with the
Kaggle metric and writes the best setting to <out>_best.json.
test: applies --config (that json) and writes the new held-out rows.

  python heldout_bank.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl \
     --emb "../feats/emb_cpu_train_s*of4.npz" --yaw_dir ../feats/yaw_seq_h --gain 1.0 \
     --cluster_csv ../feats/fs11_cluster.csv --tracks 2025_hungarian,2025_canadian,2025_austrian \
     --preds ../feats/fs11_2025_hungarian.csv,../feats/fs11_2025_canadian.csv,../feats/fs11_2025_austrian.csv \
     --out ../feats/fs11_bank.csv
"""
import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd
import torch

from f1common import PATH_FRACS, SUB_COLS, nfc, score_predictions, true_path_points
from retrieve import joint_fit, load_emb


def tables(priors):
    out = {}
    for t, rec in priors["tracks"].items():
        g = rec["geom"]
        v = rec["v_emp"] if rec["v_emp"] is not None else rec["v_sim"]
        v = np.maximum(v, 5.0)
        T = np.concatenate([[0.0], np.cumsum(np.diff(g.s) / (0.5 * (v[1:] + v[:-1])))])
        out[t] = dict(g=g, s=g.s, T=T, L=g.L, v=v, psi=np.degrees(g.psi))
    return out


class Clip:
    pass


def load_clip(yaw_dir, cid, gain):
    f = os.path.join(yaw_dir, cid + ".npz")
    if not os.path.exists(f):
        return None
    d = np.load(f)
    c = Clip()
    t = d["t"].astype(float)
    yaw = d["yaw"].astype(float)
    c.t = t[: len(yaw) + 1]
    c.h = np.concatenate([[0.0], np.cumsum(yaw * gain)])[: len(c.t)]
    c.dur = (int(d["n_raw_frames"]) - 1) / float(d["native_fps"])
    c.spd = None
    if "speed" in d.files and len(d["speed"]) == len(yaw):
        c.spd = (0.5 * (c.t[1:] + c.t[:-1]), np.maximum(d["speed"].astype(float), 5.0))
    return c


def heading_mse(trk, clip, T0, a):
    T, s, psi = trk["T"], trk["s"], trk["psi"]
    tt = np.minimum(T0 + a * clip.t, T[-1])
    st = np.interp(tt, T, s)
    pr = np.interp(st, s, psi) - np.interp(np.interp(T0, T, s), s, psi)
    return float(np.mean((clip.h - pr) ** 2))


def speed_alpha(trk, clip, T0, a0, lo, hi):
    if clip.spd is None:
        return a0
    T, s, v = trk["T"], trk["s"], trk["v"]
    a = a0
    for _ in range(3):
        st = np.interp(np.minimum(T0 + a * clip.spd[0], T[-1]), T, s)
        a = float(np.clip(np.exp(np.median(np.log(clip.spd[1]) - np.log(np.interp(st, s, v)))), lo, hi))
    return a


def rows_from(trk, cid, tname, T0, a, dur):
    T, s, g = trk["T"], trk["s"], trk["g"]
    s0 = float(np.interp(T0, T, s))
    se = float(np.interp(min(T0 + a * dur, T[-1]), T, s))
    sp = np.interp(np.minimum(T0 + a * PATH_FRACS * dur, T[-1]), T, s)
    px, py = g.xy_at(sp)
    r = dict(clip_id=cid, track=tname, fraction_start=float(g.s_to_frac(s0)), fraction_end=float(g.s_to_frac(se)))
    for i in range(6):
        r[f"x{i+1}"] = float(px[i]); r[f"y{i+1}"] = float(py[i])
    return r


def run_circuit(trk, tname, cids, st0, a0, clips, E, a, refine, rounds, log):
    """returns {variant_round: (T0 array, a array)} for this circuit."""
    T, s = trk["T"], trk["s"]
    n = len(cids)
    T0 = np.array([np.interp(x, s, T) for x in st0])
    al = np.array(a0, float)
    pos = {c: i for i, c in enumerate(E["clips"])}
    ci = np.array([pos.get(c, -1) for c in cids])
    have = ci >= 0
    fsel = np.isin(E["clip"], ci[have])
    femb = torch.from_numpy(E["emb"][fsel].astype(np.float32))
    ft = E["t"][fsel].astype(float)
    remap = {int(c): k for k, c in enumerate(ci) if c >= 0}
    fown = np.array([remap[int(c)] for c in E["clip"][fsel]])
    k = min(a.k, max(len(femb) - 1, 1))
    nb_j, nb_s = [], []
    for i in range(0, len(femb), 4096):
        sim = femb[i:i + 4096] @ femb.T
        same = torch.from_numpy(fown[i:i + 4096][:, None] == fown[None, :])
        sim[same] = -1
        v, j = torch.topk(sim, k, dim=1)
        nb_s.append(v.numpy()); nb_j.append(j.numpy())
    nb_s = np.concatenate(nb_s); nb_j = np.concatenate(nb_j)
    wsim = np.exp((nb_s - 1.0) / a.temp)
    by_clip = [np.where(fown == q)[0] for q in range(n)]
    trust = np.ones(n)
    changed = np.zeros(n, bool)
    hist = {}
    for r in range(1, rounds + 1):
        newT0, newal, sup_new = T0.copy(), al.copy(), np.zeros(n)
        nflip = nref = 0
        for q in range(n):
            fr = by_clip[q]
            if len(fr) < 2 or clips[q] is None:
                continue
            J = nb_j[fr].ravel(); jc = fown[J]
            Tn = T0[jc] + al[jc] * ft[J]
            tq = np.repeat(ft[fr], k)
            w = wsim[fr].ravel() * trust[jc]
            okn = (Tn >= 0) & (Tn <= T[-1])
            if okn.sum() < 3:
                continue
            Tn, tq, w, jc = Tn[okn], tq[okn], w[okn], jc[okn]
            jf = joint_fit(T, s, trk["L"], Tn, tq, w, clips[q].dur, a_lo=a.a_lo, a_hi=a.a_hi, inl_s=a.inl_s)
            tot = w.sum()
            cur_in = np.abs(Tn - T0[q] - al[q] * tq) < a.inl_s
            sup_cur = w[cur_in].sum()
            if jf is None:
                sup_new[q] = sup_cur / tot
                continue
            T0c, ac = jf
            cand_in = np.abs(Tn - T0c - ac * tq) < a.inl_s
            sup_c = w[cand_in].sum(); nclip = len(set(jc[cand_in].tolist()))
            dist = abs(np.interp(T0c, T, s) - np.interp(T0[q], T, s))
            if (dist > a.flip_m and sup_c >= a.ratio * max(sup_cur, 1e-9) and sup_c >= a.min_frac * tot
                    and nclip >= a.min_clips):
                ac2 = speed_alpha(trk, clips[q], T0c, al[q], a.a_lo, a.a_hi)
                if T0c + ac2 * clips[q].dur > T[-1]:
                    ac2 = ac
                if heading_mse(trk, clips[q], T0c, ac2) <= heading_mse(trk, clips[q], T0[q], al[q]) + a.yaw_tol:
                    newT0[q], newal[q] = T0c, ac2; nflip += 1; changed[q] = True
                    sup_new[q] = sup_c / tot
                    continue
            if refine and dist <= a.flip_m and nclip >= a.min_clips and sup_c >= sup_cur:
                newT0[q] = (1 - a.blend) * T0[q] + a.blend * T0c; nref += 1; changed[q] = True
            sup_new[q] = max(sup_cur, sup_c if refine else 0) / tot
        T0, al = newT0, newal
        trust = np.clip(sup_new, 0.05, 1.0)
        log(f"[bank] {tname} {'refine' if refine else 'flip'} round {r}: {nflip} flips, {nref} refinements, "
            f"median trust {np.median(trust):.2f}")
        hist[r] = (T0.copy(), al.copy(), changed.copy())
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "test"], required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--priors", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--yaw_dir", required=True)
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--cluster_csv", required=True, help="heldout.py output (rows of the unknown clips)")
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--preds", required=True, help="match.py csvs (restricted per circuit), same order; *_diag.csv used for alpha")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None, help="test: json written by eval (<out>_best.json)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--inl_s", type=float, default=0.5)
    ap.add_argument("--flip_m", type=float, default=100.0)
    ap.add_argument("--ratio", type=float, default=2.0)
    ap.add_argument("--min_frac", type=float, default=0.2)
    ap.add_argument("--min_clips", type=int, default=3)
    ap.add_argument("--yaw_tol", type=float, default=64.0)
    ap.add_argument("--blend", type=float, default=0.5)
    ap.add_argument("--a_lo", type=float, default=0.8)
    ap.add_argument("--a_hi", type=float, default=1.25)
    a = ap.parse_args()
    log = lambda m: print(m, flush=True)

    variants = [("flip", False), ("refine", True)]
    pick = None
    if a.mode == "test" and a.config:
        cfg = json.load(open(a.config))
        for k_, v_ in cfg.get("args", {}).items():
            setattr(a, k_, v_)
        pick = (cfg["variant"], int(cfg["round"]))
        variants = [v for v in variants if v[0] == pick[0]]
        a.rounds = pick[1]
        log(f"[bank] test config: {cfg}")

    pri = pickle.load(open(a.priors, "rb"))
    trk = tables(pri)
    tracks = [nfc(t) for t in a.tracks.split(",") if t]
    files = [f for f in a.preds.split(",") if f]
    base = pd.read_csv(a.cluster_csv, encoding="utf-8")
    base["track"] = base.track.map(nfc)
    E = load_emb(a.emb)
    results = {}  # (variant, round) -> DataFrame
    results[("input", 0)] = base[SUB_COLS].copy()
    for vname, refine in variants:
        rows = {}
        for t, f in zip(tracks, files):
            sub = base[base.track == t]
            if len(sub) < 5:
                continue
            dg = pd.read_csv(f.replace(".csv", "_diag.csv"), encoding="utf-8").set_index("clip_id")
            cids = sub.clip_id.tolist()
            L = trk[t]["L"]
            st0 = (sub.fraction_start.to_numpy() * L)
            a0 = dg.reindex(cids)["alpha"].fillna(1.0).to_numpy()
            clips = [load_clip(a.yaw_dir, c, a.gain) for c in cids]
            log(f"[bank] {t}: {len(cids)} clips, {sum(c is not None for c in clips)} with yaw files")
            hist = run_circuit(trk[t], t, cids, st0, a0, clips, E, a, refine, a.rounds, log)
            for r, (T0, al, chg) in hist.items():
                rr = rows.setdefault(r, [])
                for q, c in enumerate(cids):
                    if clips[q] is None or not chg[q]:  # untouched clips keep the matcher's own row
                        rr.append(sub[sub.clip_id == c][SUB_COLS].iloc[0].to_dict())
                    else:
                        rr.append(rows_from(trk[t], c, t, T0[q], al[q], clips[q].dur))
        others = base[~base.clip_id.isin({r_["clip_id"] for rr in rows.values() for r_ in rr})][SUB_COLS]
        for r, rr in rows.items():
            results[(vname, r)] = pd.concat([pd.DataFrame(rr)[SUB_COLS], others], ignore_index=True)

    if a.mode == "test":
        key = pick if pick else ("flip", a.rounds)
        out = results[key]
        out.to_csv(a.out, index=False, encoding="utf-8")
        moved = (out.set_index("clip_id").fraction_start - base.set_index("clip_id").fraction_start.reindex(out.clip_id).values)
        log(f"[bank] {key}: wrote {len(out)} rows -> {a.out}; {int((moved.abs() > 1e-6).sum())} clips changed")
        return

    # ---- eval ----
    train = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8")
    train["track"] = train.track.map(nfc)
    ids = base.clip_id.tolist()
    truth = train.set_index("clip_id").loc[ids]
    lengths = {t: r["geom"].L for t, r in pri["tracks"].items()}
    tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
    tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
    tps = {c: true_path_points(tel.get_group(c), truth.loc[c, "duration_s"]) for c in ids}
    H = set(tracks)
    tab = []
    for key, df in results.items():
        sc = score_predictions(df.set_index("clip_id"), truth, lengths, tps)
        ok = sc[sc.track_ok]
        hh = sc[sc.track.isin(H)]
        tab.append(dict(variant=key[0], round=key[1], score=sc.score.mean(), score_heldout_clips=hh.score.mean(),
                        start_med=ok.e_start_m.median(), start_mean=ok.e_start_m.mean(),
                        start_gt100=(ok.e_start_m > 100).mean(), span_med=ok.e_span_m.median(),
                        s_start=ok.s_start.mean(), s_span=ok.s_span.mean(), s_path=ok.s_path.mean()))
        if key == ("input", 0):
            sc0 = sc
        else:
            d = (sc.score - sc0.score.reindex(sc.index))
            tab[-1].update(improved=int((d > 0.01).sum()), worsened=int((d < -0.01).sum()))
    t = pd.DataFrame(tab)
    pd.set_option("display.width", 250)
    log("\n==== pseudo-labelled bank on held-out circuits (input = current pipeline) ====")
    log(t.round(4).to_string(index=False))
    best = t.iloc[int(np.argmax(t.score.to_numpy()))]
    keep = ["k", "temp", "inl_s", "flip_m", "ratio", "min_frac", "min_clips", "yaw_tol", "blend", "a_lo", "a_hi"]
    cfg = dict(variant=best.variant, round=int(best["round"]), score=float(best.score),
               input_score=float(t[t.variant == "input"].score.iloc[0]), args={k_: getattr(a, k_) for k_ in keep})
    json.dump(cfg, open(a.out.replace(".csv", "_best.json"), "w"), indent=1)
    results[(best.variant, int(best["round"]))].to_csv(a.out, index=False, encoding="utf-8")
    log(f"\n[bank] best: {best.variant} round {int(best['round'])}  score {best.score:.4f} "
        f"(input {cfg['input_score']:.4f}) -> {a.out.replace('.csv', '_best.json')}")


if __name__ == "__main__":
    main()
