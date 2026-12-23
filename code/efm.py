"""Exact frame matching (EFM) against SAME-LAP training clips.

60% of training clips overlap another clip of the same lap with a different cut point (overlap_check.py). A frame
of a test clip that is the very same video frame as a frame of a training clip has an exact position: that training
clip's telemetry track_fraction at that time. Per query clip:
  1. candidates = training clips on its (predicted) circuit whose labelled range overlaps the predicted range +-150 m
  2. query frames (10 fps) vs every candidate frame (50 fps), tiny scenery thumbnails, normalised squared distance;
     a candidate is the same lap if >= --min_anchors query frames match below --thr with ONE constant time offset
  3. exact positions on the covered part of the clip; outside it, extrapolation with the clip's learned cumulative
     distance (slope fitted on the covered part when it spans >= 60 m, else 1)
  4. start / end / path (map centreline at the path times)
eval: queries = grouped-validation clips (pool = all other training clips, never the query); compares with the current
      rows per coverage bucket (both ends covered / one end / middle only) and writes the per-bucket rule to --rule_out.
test: queries = seen-routed test clips of --rows; applies --rule; clips that already got exact labels from a longer
      training window that shares their end (A_exact) are left as they are.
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


def load_thumb(cid):
    f = os.path.join(G["thumb_dir"], cid + ".npy")
    if not os.path.exists(f):
        return None
    x = np.load(f).astype(np.float32)
    x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1.0)
    return x


def query(cid):
    r = G["rows"].loc[cid]; t = nfc(r.track); geo = G["geom"].get(t)
    if geo is None:
        return cid, None
    Lq = load_thumb(cid)
    if Lq is None:
        return cid, None
    qstep = G["qstep"]
    Q = Lq[::qstep] if G["q_is_50fps"] else Lq                     # 10 fps query frames
    tq = np.arange(len(Q)) * 0.1
    s0p, s1p = geo.frac_to_s(r.fraction_start), geo.frac_to_s(r.fraction_end)
    C = G["cands"].get(t)
    if C is None:
        return cid, None
    cs = C["s0"]; ce = C["s1"]
    idx = np.where((cs < s1p + 150) & (ce > s0p - 150) & (C["ids"] != cid))[0]
    excl = G["excl"].get(cid, set())
    q2 = (Q ** 2).sum(1); D = Q.shape[1]
    acc = []
    for j in idx:
        c = C["ids"][j]
        if c in excl:
            continue
        X = load_thumb(c)
        if X is None:
            continue
        d = (q2[:, None] + (X ** 2).sum(1)[None] - 2 * Q @ X.T) / D
        k = d.argmin(1); dm = d[np.arange(len(Q)), k]
        ok = dm < G["thr"]
        if ok.sum() < G["min_anchors"]:
            continue
        off = k[ok] / 50.0 - tq[ok]
        mo = np.median(off); cons = np.abs(off - mo) <= 0.03
        if cons.sum() < G["min_anchors"]:
            continue
        acc.append((c, float(np.median(off[cons])), int(cons.sum()), float(np.median(dm[ok][cons]))))
    if not acc:
        return cid, None
    durq = G["dur"][cid]
    a_exact = any(abs(off - (G["dur"][c] - durq)) < 0.06 and G["dur"][c] >= durq - 0.03 for c, off, _, _ in acc)
    # exact positions on a 0.1 s grid
    tg = np.arange(0, durq + 1e-6, 0.1); S = []
    for c, off, n, dm in acc:
        tel = G["tel"][c]; tc = tg + off
        m = (tc >= tel[0][0]) & (tc <= tel[0][-1])
        s = np.full(len(tg), np.nan); s[m] = geo.frac_to_s(np.interp(tc[m], tel[0], tel[1]))
        S.append(s)
    S = np.array(S)
    import warnings
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        med = np.nanmedian(S, 0)
    cov = np.isfinite(med)
    if cov.sum() < 3:
        return cid, None
    sc = speed_curve(G["yaw_dir"], cid)
    if sc is None:
        return cid, None
    tt, cum, dur_s = sc
    cg = np.interp(tg, tt, cum)
    ti = np.where(cov)[0]
    span_cov = med[ti[-1]] - med[ti[0]]
    if span_cov >= 60 and cg[ti[-1]] - cg[ti[0]] > 1:
        k = np.clip(np.polyfit(cg[ti], med[ti], 1)[0], 0.9, 1.1)
    else:
        k = 1.0
    s_t = med.copy()
    lo, hi = ti[0], ti[-1]
    s_t[:lo] = med[lo] - k * (cg[lo] - cg[:lo]); s_t[hi + 1:] = med[hi] + k * (cg[hi + 1:] - cg[hi])
    # fill interior gaps linearly in cum
    gap = ~np.isfinite(s_t)
    if gap.any():
        s_t[gap] = np.interp(cg[gap], cg[~gap], s_t[~gap])
    s_start = s_t[0]; s_end = s_t[-1] if abs(tg[-1] - durq) < 0.05 else s_t[-1] + k * (np.interp(durq, tt, cum) - cg[-1])
    tp = PATH_FRACS * durq; sp = np.interp(tp, tg, s_t)
    xp, yp = geo.xy_at(np.clip(sp, 0, geo.L))
    row = dict(clip_id=cid, track=r.track, fraction_start=float(np.clip(geo.s_to_frac(np.clip(s_start, 0, geo.L)), 0, 1)),
               fraction_end=float(np.clip(geo.s_to_frac(np.clip(s_end, 0, geo.L)), 0, 1)),
               **{f"x{i+1}": float(xp[i]) for i in range(6)}, **{f"y{i+1}": float(yp[i]) for i in range(6)})
    info = dict(n_cand=len(acc), cov=float(cov.mean()), start_cov=bool(cov[0] or cov[:3].any()),
                end_cov=bool(cov[-3:].any()), a_exact=a_exact, k=float(k))
    return cid, (row, info)


def hybrid(E, info, rows):
    """keep EFM path and the covered end(s); an uncovered end comes from the current rows."""
    H = E.copy()
    for c in H.index:
        if not info.loc[c, "start_cov"]:
            H.loc[c, "fraction_start"] = rows.loc[c, "fraction_start"]
        if not info.loc[c, "end_cov"]:
            H.loc[c, "fraction_end"] = rows.loc[c, "fraction_end"]
    return H


def bucket(i):
    if i["start_cov"] and i["end_cov"]:
        return "both"
    if i["start_cov"] or i["end_cov"]:
        return "one_end"
    return "middle"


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
    ap.add_argument("--thr", type=float, default=-1, help="< 0: calibrate")
    ap.add_argument("--min_anchors", type=int, default=4)
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--rule", default=None)
    ap.add_argument("--rule_out", default="../feats/efm_rule.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    pri = pickle.load(open(a.priors, "rb"))
    G["geom"] = {nfc(t): r["geom"] for t, r in pri["tracks"].items()}
    G["thumb_dir"] = a.thumb_dir; G["yaw_dir"] = a.yaw_dir; G["min_anchors"] = a.min_anchors
    tr = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc)
    rows = pd.read_csv(a.rows, encoding="utf-8").set_index("clip_id"); rows["track"] = rows.track.map(nfc)
    hold = set(nfc(t) for t in a.exclude_tracks.split(",") if t)
    if a.mode == "eval":
        val = set(l.strip() for l in open(a.val_ids) if l.strip())
        rows = rows[rows.index.isin(val) & ~rows.track.isin(hold)]
        G["q_is_50fps"] = True
    else:
        rows = rows[rows.track.isin(set(tr.track))]                   # seen-routed test clips only
        G["q_is_50fps"] = False
    G["qstep"] = 5; G["rows"] = rows
    tr = tr[tr.clip_id.map(lambda c: os.path.exists(os.path.join(a.thumb_dir, c + ".npy")))]
    G["dur"] = tr.set_index("clip_id").duration_s.to_dict()
    if a.mode == "test":
        import cv2, glob
        for f in glob.glob(f"{a.data_dir}/validation/**/*.mp4", recursive=True):
            c = os.path.basename(f)[:-4]
            if c in rows.index:
                cap = cv2.VideoCapture(f); G["dur"][c] = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 50); cap.release()
    cands = {}
    for t, g in tr.groupby("track"):
        geo = G["geom"][t]
        cands[t] = dict(ids=g.clip_id.to_numpy(), s0=geo.frac_to_s(g.fraction_start.to_numpy()), s1=geo.frac_to_s(g.fraction_end.to_numpy()))
    G["cands"] = cands
    tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction"])
    G["tel"] = {c: (g.t_s.to_numpy(), g.track_fraction.to_numpy()) for c, g in tel.groupby("clip_id")}
    G["excl"] = {}
    # ---- threshold: identical frames (shared-end train pairs) vs neighbouring frames of one clip ----
    if a.thr < 0:
        ge = tr.groupby(["track", tr.fraction_end.round(6)]).clip_id.apply(list)
        same = [(l[0], l[1]) for l in ge if len(l) > 1][:400]
        d_id = []
        for x, y in same:
            X, Y = load_thumb(x), load_thumb(y)
            if X is not None and Y is not None:
                d_id.append(((X[-1] - Y[-1]) ** 2).mean())
        d_nb = []
        for c in tr.clip_id.sample(300, random_state=0):
            X = load_thumb(c)
            if X is not None and len(X) > 60:
                d_nb.append(((X[30:-1:10] - X[31::10]) ** 2).mean(1))
        d_id = np.array(d_id); d_nb = np.concatenate(d_nb)
        thr = float(np.sqrt(max(np.percentile(d_id, 95), 1e-4) * np.percentile(d_nb, 50)))
        print(f"[efm] identical frames: median {np.median(d_id):.4f} p95 {np.percentile(d_id, 95):.4f}; "
              f"adjacent frames (20 ms apart): p5 {np.percentile(d_nb, 5):.4f} median {np.median(d_nb):.4f} -> thr {thr:.4f}", flush=True)
    else:
        thr = a.thr
    G["thr"] = thr
    print(f"[efm] {a.mode}: {len(rows)} query clips, {len(tr)} candidate training clips  ({(time.time()-t0)/60:.1f} min)", flush=True)
    res = {}
    with mp.get_context("fork").Pool(a.workers) as p:
        for i, (cid, out) in enumerate(p.imap_unordered(query, list(rows.index), chunksize=8)):
            if out is not None:
                res[cid] = out
            if (i + 1) % 1000 == 0:
                print(f"[efm] {i+1}/{len(rows)}  matched {len(res)}  {(time.time()-t0)/60:.1f} min", flush=True)
    info = pd.DataFrame.from_dict({c: v[1] for c, v in res.items()}, orient="index")
    E = pd.DataFrame([v[0] for v in res.values()]).set_index("clip_id") if res else pd.DataFrame()
    print(f"[efm] matched {len(res)} of {len(rows)} query clips ({100*len(res)/max(len(rows),1):.1f}%)")
    if len(info):
        info["bucket"] = [bucket(i) for i in info.to_dict("records")]
        print(f"[efm] buckets: {info.bucket.value_counts().to_dict()}; mean coverage {info['cov'].mean()*100:.1f}%; "
              f"candidates per matched clip {info.n_cand.mean():.1f}; A_exact-like {info.a_exact.mean()*100:.1f}%")
    if a.mode == "eval":
        truth = tr.set_index("clip_id").loc[[c for c in rows.index if c in G["dur"]]]
        telx = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
        telx = telx[telx.clip_id.isin(set(truth.index))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
        tps = {c: true_path_points(telx.get_group(c), truth.loc[c, "duration_s"]) for c in truth.index}
        Ld = {t: g.L for t, g in G["geom"].items()}
        base = score_predictions(rows.loc[truth.index], truth, Ld, tps)
        mod = rows.copy(); mod.loc[E.index, E.columns] = E.values
        new = score_predictions(mod.loc[truth.index], truth, Ld, tps)
        H = hybrid(E, info, rows)
        modh = rows.copy(); modh.loc[H.index, H.columns] = H.values
        newh = score_predictions(modh.loc[truth.index], truth, Ld, tps)
        rule = {}
        print("\n==== EFM vs current rows on matched validation clips, per coverage bucket ====")
        for b in ("both", "one_end", "middle"):
            ids = info.index[info.bucket == b]
            ids = [c for c in ids if c in base.index]
            if not ids:
                continue
            B, N = base.loc[ids], new.loc[ids]
            okb = B.track_ok & N.track_ok
            print(f"  {b:8s} {len(ids):5d} clips: score {B.score.mean():.4f} -> {N.score.mean():.4f}; start err med "
                  f"{B.e_start_m[okb].median():.1f} -> {N.e_start_m[okb].median():.1f} m; span err med {B.e_span_m[okb].median():.1f} -> "
                  f"{N.e_span_m[okb].median():.1f} m; s_path {B.s_path[okb].mean():.4f} -> {N.s_path[okb].mean():.4f}")
            Nh = newh.loc[ids]
            print(f"  {'':8s} hybrid (uncovered end kept): score {Nh.score.mean():.4f}; start err med {Nh.e_start_m[okb].median():.1f} m; "
                  f"span err med {Nh.e_span_m[okb].median():.1f} m")
            opts = {"full": N.score.mean(), "hyb": Nh.score.mean()}
            k = max(opts, key=opts.get)
            rule[b] = k if opts[k] > B.score.mean() + 0.002 else None
        use = [c for c in info.index if rule.get(info.loc[c, "bucket"])]
        mod2 = rows.copy()
        for c in use:
            src = E if rule[info.loc[c, "bucket"]] == "full" else H
            mod2.loc[c, E.columns] = src.loc[c].values
        fin = score_predictions(mod2.loc[truth.index], truth, Ld, tps)
        print(f"[efm] rule {rule}: all validation clips {base.score.mean():.4f} -> {fin.score.mean():.4f} ({fin.score.mean() - base.score.mean():+.4f})")
        json.dump(dict(rule=rule, thr=thr), open(a.rule_out, "w"))
        return
    rj = json.load(open(a.rule))
    use = [c for c in info.index if rj["rule"].get(info.loc[c, "bucket"]) and not info.loc[c, "a_exact"]]
    S = pd.read_csv(a.rows, encoding="utf-8").set_index("clip_id")
    old = S.loc[use].copy()
    H = hybrid(E, info, S)
    for c in use:
        v = rj["rule"][info.loc[c, "bucket"]]
        src = H if v == "hyb" else E                     # 'full' (or True from an older rule file)
        S.loc[c, E.columns] = src.loc[c].values
    S.reset_index()[SUB_COLS].to_csv(a.out, index=False, encoding="utf-8")
    Ld = {t: g.L for t, g in G["geom"].items()}
    mv = (S.loc[use].fraction_start - old.fraction_start).abs() * old.track.map(lambda t: Ld.get(nfc(t), 5000))
    print(f"[efm] test: replaced {len(use)} rows ({info.loc[use].bucket.value_counts().to_dict() if use else {}}); "
          f"start moved median {mv.median():.1f} m, > 20 m {(mv > 20).mean()*100:.1f}% -> {a.out}")


if __name__ == "__main__":
    main()
