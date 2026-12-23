"""Same-lap linking AMONG unlabelled clips (test <-> test), then a consensus trajectory per lap segment.

Test clips rarely share a lap with training clips (16%), but they share source videos with EACH OTHER a lot (33% even
share their last frame). Clips of one lap that overlap in time have identical frames at a fixed time offset. Linking
them (exact frame matches, as in efm.py) puts every clip of a connected group on one common time axis tau. Each
member's current row gives a trajectory s_i(t) = start_i + (end_i - start_i) * cum_i(t) / cum_i(dur_i) (learned
distance). The consensus s(tau) = median over the members covering tau (members within --agree m of the median);
each member then gets start = s(tau_i), end = s(tau_i + dur_i) (variant 'ends'), and optionally its path points from
the consensus too (variant 'path').
eval-seen : grouped-validation clips linked among THEMSELVES (labels unused for linking) - like test<->test
eval-unseen: the 3 held-out circuits of the simulation, linked among themselves
test      : all test clips of --rows linked among themselves (needs 50 fps test thumbnails)
"""
import argparse
import os
import pickle
import time
import warnings
import multiprocessing as mp
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from f1common import PATH_FRACS, SUB_COLS, nfc, score_predictions, true_path_points
from speed_span import speed_curve

G = {}


def load(cid, step=1):
    f = os.path.join(G["thumb_dir"], cid + ".npy")
    if not os.path.exists(f):
        return None
    x = np.load(f)[::step].astype(np.float32)
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1.0)


def links_of(cid):
    """same-lap partners of cid among the pool: [(other, offset_s)] with t_other = t_cid + offset."""
    r = G["rows"].loc[cid]; t = r.track; P = G["pool"].get(t)
    Q = load(cid, 5)
    if Q is None or P is None:
        return cid, []
    tq = np.arange(len(Q)) * 0.1
    idx = np.where((P["s0"] < G["s1"][cid] + 150) & (P["s1"] > G["s0"][cid] - 150) & (P["ids"] != cid))[0]
    q2 = (Q ** 2).sum(1); out = []
    for j in idx:
        c = P["ids"][j]; X = load(c, 1)
        if X is None:
            continue
        d = (q2[:, None] + (X ** 2).sum(1)[None] - 2 * Q @ X.T) / Q.shape[1]
        k = d.argmin(1); dm = d[np.arange(len(Q)), k]; ok = dm < G["thr"]
        if ok.sum() < 4:
            continue
        off = k[ok] / 50.0 - tq[ok]; mo = np.median(off); cons = np.abs(off - mo) <= 0.03
        if cons.sum() >= 4:
            out.append((c, float(np.median(off[cons]))))
    return cid, out


def components(edges, nodes):
    adj = defaultdict(list)
    for a, b, o in edges:                    # t_b = t_a + o  ->  tau_b = tau_a - o
        adj[a].append((b, o)); adj[b].append((a, -o))
    tau = {}; comp = {}; k = 0
    for n in nodes:
        if n in tau or n not in adj:
            continue
        tau[n] = 0.0; comp[n] = k; dq = deque([n])
        while dq:
            u = dq.popleft()
            for v, o in adj[u]:
                if v not in tau:
                    tau[v] = tau[u] - o; comp[v] = k; dq.append(v)
        k += 1
    return tau, comp


def traj(cid, r, geo):
    sc = speed_curve(G["yaw_dir"], cid)
    if sc is None:
        return None
    tt, cum, _ = sc; dur = G["dur"].get(cid)
    if dur is None:
        return None
    tg = np.arange(0, dur + 1e-6, 0.1); cg = np.interp(tg, tt, cum); D = np.interp(dur, tt, cum)
    s0, s1 = geo.frac_to_s(r.fraction_start), geo.frac_to_s(r.fraction_end)
    return tg, s0 + (s1 - s0) * cg / max(D, 1.0)


def consensus(rows, tau, comp, agree, variant):
    out = rows.copy(); changed = []
    by = defaultdict(list)
    for c, k in comp.items():
        if c in rows.index:
            by[k].append(c)
    for k, cs in by.items():
        if len(cs) < 2:
            continue
        tr_ = rows.loc[cs].track.map(nfc)
        t = tr_.mode().iloc[0]; cs = [c for c in cs if nfc(rows.loc[c, "track"]) == t]
        geo = G["geom"][t]
        T = {c: traj(c, rows.loc[c], geo) for c in cs}
        T = {c: v for c, v in T.items() if v is not None}
        if len(T) < 2:
            continue
        lo = min(tau[c] for c in T); hi = max(tau[c] + T[c][0][-1] for c in T)
        grid = np.arange(lo, hi + 0.05, 0.1)
        M = np.full((len(T), len(grid)), np.nan)
        for i, (c, (tg, s)) in enumerate(T.items()):
            x = np.concatenate([[tau[c] + tg[0] - 0.06], tau[c] + tg, [tau[c] + tg[-1] + 0.06]])
            y = np.concatenate([[s[0]], s, [s[-1]]])
            M[i] = np.interp(grid, x, y, left=np.nan, right=np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            med = np.nanmedian(M, 0)
            M2 = np.where(np.abs(M - med[None]) <= agree, M, np.nan)
            med2 = np.nanmedian(M2, 0)
        for c, (tg, s) in T.items():
            gm = np.isfinite(med2)
            if gm.sum() < 2:
                continue
            sg = np.interp(tau[c] + tg, grid[gm], med2[gm])
            out.loc[c, "fraction_start"] = float(np.clip(geo.s_to_frac(np.clip(sg[0], 0, geo.L)), 0, 1))
            out.loc[c, "fraction_end"] = float(np.clip(geo.s_to_frac(np.clip(sg[-1], 0, geo.L)), 0, 1))
            if variant == "path":
                sp = np.interp(PATH_FRACS * tg[-1], tg, sg); xp, yp = geo.xy_at(np.clip(sp, 0, geo.L))
                for q in range(6):
                    out.loc[c, f"x{q+1}"] = float(xp[q]); out.loc[c, f"y{q+1}"] = float(yp[q])
            changed.append(c)
    return out, changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval-seen", "eval-unseen", "test"], required=True)
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--thumb_dir", default="../feats/thumbs")
    ap.add_argument("--priors", default="../feats/priors_full.pkl")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--yaw_dir", required=True, help="yaw/speed dir (learned distance); test: 'seen_dir,unseen_dir'")
    ap.add_argument("--val_ids", default="../data/val_grp_ids.txt")
    ap.add_argument("--tracks", default="2025_hungarian,2025_canadian,2025_austrian")
    ap.add_argument("--thr", type=float, default=0.0074)
    ap.add_argument("--agrees", default="30,60")
    ap.add_argument("--rule", default=None, help="test: 'variant:agree' for seen and unseen, e.g. ends:30,path:60")
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--out", default=None)
    ap.add_argument("--res_out", default=None, help="eval: json {variant:agree: gain on all clips}")
    a = ap.parse_args()
    t0 = time.time()
    G["geom"] = {nfc(t): r["geom"] for t, r in pickle.load(open(a.priors, "rb"))["tracks"].items()}
    G["thumb_dir"] = a.thumb_dir; G["thr"] = a.thr
    tr = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc)
    rows = pd.read_csv(a.rows, encoding="utf-8").set_index("clip_id"); rows["track"] = rows.track.map(nfc)
    H = [nfc(t) for t in a.tracks.split(",")]
    if a.mode == "eval-seen":
        val = set(l.strip() for l in open(a.val_ids) if l.strip())
        rows = rows[rows.index.isin(val) & ~rows.track.isin(H)]
    elif a.mode == "eval-unseen":
        rows = rows[rows.track.isin(H) & rows.index.isin(set(tr.clip_id))]
    rows = rows[rows.track.isin(set(G["geom"]))]
    rows = rows[[os.path.exists(os.path.join(a.thumb_dir, c + ".npy")) for c in rows.index]]
    G["dur"] = tr.set_index("clip_id").duration_s.to_dict()
    if a.mode == "test":
        import cv2, glob
        for f in glob.glob(f"{a.data_dir}/validation/**/*.mp4", recursive=True):
            c = os.path.basename(f)[:-4]
            cap = cv2.VideoCapture(f); G["dur"][c] = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 50); cap.release()
        n50 = sum(np.load(os.path.join(a.thumb_dir, c + ".npy"), mmap_mode="r").shape[0] > 1.5 * G["dur"].get(c, 1) * 10 for c in rows.index[:50])
        print(f"[tlink] test thumbnails at 50 fps for {n50}/50 sampled clips (must be 50 fps)", flush=True)
    G["rows"] = rows
    G["s0"] = {c: G["geom"][r.track].frac_to_s(r.fraction_start) for c, r in rows.iterrows()}
    G["s1"] = {c: G["geom"][r.track].frac_to_s(r.fraction_end) for c, r in rows.iterrows()}
    G["pool"] = {t: dict(ids=g.index.to_numpy(), s0=np.array([G["s0"][c] for c in g.index]), s1=np.array([G["s1"][c] for c in g.index]))
                 for t, g in rows.groupby("track")}
    print(f"[tlink] {a.mode}: {len(rows)} clips  ({(time.time()-t0)/60:.1f} min)", flush=True)
    edges = []
    with mp.get_context("fork").Pool(a.workers) as p:
        for i, (cid, out) in enumerate(p.imap_unordered(links_of, list(rows.index), chunksize=8)):
            edges += [(cid, c, o) for c, o in out]
            if (i + 1) % 2000 == 0:
                print(f"[tlink] {i+1}/{len(rows)} clips, {len(edges)} links  {(time.time()-t0)/60:.1f} min", flush=True)
    tau, comp = components(edges, list(rows.index))
    sz = pd.Series(comp).value_counts()
    print(f"[tlink] {len(edges)} same-lap links; {len(tau)} clips ({100*len(tau)/len(rows):.1f}%) in {len(sz)} groups; "
          f"group size median {sz.median():.0f}, max {sz.max()}; clips in groups of >= 3: {sz[sz >= 3].sum()}", flush=True)
    if a.mode != "test":
        G["yaw_dir"] = a.yaw_dir
        ids = list(rows.index); truth = tr.set_index("clip_id").loc[ids]
        tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
        tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
        tps = {c: true_path_points(tel.get_group(c), truth.loc[c, "duration_s"]) for c in ids}
        Ld = {t: g.L for t, g in G["geom"].items()}
        base = score_predictions(rows.loc[ids], truth, Ld, tps)
        print(f"\n==== {a.mode}: consensus over same-lap groups (base {base.score.mean():.4f}) ====")
        res = {}
        for v in ("ends", "path"):
            for ag in [float(x) for x in a.agrees.split(",")]:
                mod, ch = consensus(rows, tau, comp, ag, v)
                sc = score_predictions(mod.loc[ids], truth, Ld, tps); m = sc.index.isin(ch); ok = base.track_ok & sc.track_ok & m
                print(f"  {v}:{ag:g}  {len(ch):5d} clips changed: score {base.score[m].mean():.4f} -> {sc.score[m].mean():.4f}; start err med "
                      f"{base.e_start_m[ok].median():.1f} -> {sc.e_start_m[ok].median():.1f} m (mean {base.e_start_m[ok].mean():.1f} -> "
                      f"{sc.e_start_m[ok].mean():.1f}); span med {base.e_span_m[ok].median():.1f} -> {sc.e_span_m[ok].median():.1f}; "
                      f"s_path {base.s_path[ok].mean():.4f} -> {sc.s_path[ok].mean():.4f}; ALL {base.score.mean():.4f} -> {sc.score.mean():.4f} "
                      f"({sc.score.mean() - base.score.mean():+.4f})")
                res[f"{v}:{ag:g}"] = float(sc.score.mean() - base.score.mean())
        if a.res_out:
            import json
            json.dump(res, open(a.res_out, "w"))
        return
    # ---- test ----
    yd_seen, yd_unseen = a.yaw_dir.split(",")
    rs, ru = a.rule.split(",")
    seen_t = set(tr.track)
    S = pd.read_csv(a.rows, encoding="utf-8").set_index("clip_id")
    for name, yd, rule, sel in (("seen", yd_seen, rs, rows.track.isin(seen_t)), ("unseen", yd_unseen, ru, ~rows.track.isin(seen_t))):
        if rule == "none":
            continue
        v, ag = rule.split(":"); G["yaw_dir"] = yd
        sub = rows[sel]
        mod, ch = consensus(sub, {c: x for c, x in tau.items() if c in sub.index}, {c: x for c, x in comp.items() if c in sub.index}, float(ag), v)
        S.loc[ch, mod.columns.drop("track")] = mod.loc[ch, mod.columns.drop("track")].values
        print(f"[tlink] test {name}: {rule} changed {len(ch)} clips", flush=True)
    S.reset_index()[SUB_COLS].to_csv(a.out, index=False, encoding="utf-8")
    print(f"[tlink] -> {a.out}  ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
