"""Are clips cut from the same continuous videos? (shared cut points, consecutive clips, nested windows)

Training labels show clips sharing fraction_start / fraction_end exactly. If the source laps were chopped into
consecutive or nested windows, then
  - consecutive: last frame of A ~ first frame of B (1 frame apart)  -> end_A = start_B exactly
  - nested/same end: last frames identical                           -> end_A = end_B exactly
  - same start: first frames identical                               -> start_A = start_B exactly
and a TEST clip linked to a TRAIN clip inherits an exact label; test clips linked to each other can be localised
jointly. This script measures how often that happens.

 1. label structure (train): per circuit, unique cut points, how often an end equals another clip's start, and
    whether such pairs are the same lap (telemetry speed continuity at the joint).
 2. thumbnails of the first / last frame of every clip (scenery band only, grey 96x40, normalised) -> feats/clip_ends.npz
 3. nearest-neighbour distances for last->first, first->first, last->last within train, within test and across,
    with the threshold calibrated on the train pairs that the labels say are consecutive.
"""
import argparse
import glob
import os
import time
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

W, H = 96, 40


def thumb(im):
    h = im.shape[0]
    band = im[int(0.06 * h): int(0.45 * h)]          # scenery above the car, below the logos
    g = cv2.cvtColor(cv2.resize(band, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = (g - g.mean()) / (g.std() + 1e-3)
    return g.ravel()


def ends(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, first = cap.read()
    last = None
    for k in (n - 1, n - 2, n - 3, n - 5):
        if k <= 0:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, k); ok2, im = cap.read()
        if ok2:
            last = im; break
    cap.release()
    if not ok or last is None:
        return os.path.basename(path)[:-4], None, None
    return os.path.basename(path)[:-4], thumb(first), thumb(last)


def nn(Q, D, same=None, bs=2048):
    """nearest neighbour (mean squared diff of normalised thumbnails) of each row of Q in D."""
    d2 = (D ** 2).sum(1)
    best = np.full(len(Q), np.inf, np.float32); arg = np.full(len(Q), -1)
    for a in range(0, len(Q), bs):
        q = Q[a:a + bs]
        dist = ((q ** 2).sum(1)[:, None] + d2[None] - 2 * q @ D.T) / Q.shape[1]
        if same is not None:
            idx = np.arange(a, a + len(q)); m = idx < dist.shape[1]
            dist[np.where(m)[0], idx[m]] = np.inf
        j = dist.argmin(1); best[a:a + bs] = dist[np.arange(len(q)), j]; arg[a:a + bs] = j
    return best, arg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--out", default="../feats/clip_ends.npz")
    a = ap.parse_args()
    t0 = time.time()
    tr = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8")
    # ---------------- 1. label structure ----------------
    print("===== 1. label structure (train) =====")
    rows = []
    for t, g in tr.groupby("track"):
        s = set(g.fraction_start.round(6)); e = set(g.fraction_end.round(6))
        rows.append(dict(track=t[5:], clips=len(g), uniq_start=len(s), uniq_end=len(e), end_is_a_start=len(e & s),
                         clips_end_eq_other_start=int(g.fraction_end.round(6).isin(s).sum())))
    S = pd.DataFrame(rows); print(S.to_string(index=False))
    print(f"total: {len(tr)} clips, {S.uniq_start.sum()} unique starts, {S.uniq_end.sum()} unique ends, "
          f"{S.clips_end_eq_other_start.sum()} clips whose end equals another clip's start")
    tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "speed_mps"])
    v0 = tel.groupby("clip_id").speed_mps.first(); v1 = tel.groupby("clip_id").speed_mps.last()
    pairs = []
    for t, g in tr.groupby("track"):
        st = g.assign(k=g.fraction_start.round(6)).groupby("k").clip_id.apply(list).to_dict()
        for _, r in g.iterrows():
            for b in st.get(round(r.fraction_end, 6), []):
                if b != r.clip_id:
                    pairs.append((r.clip_id, b, abs(v1.get(r.clip_id, np.nan) - v0.get(b, np.nan))))
    P = pd.DataFrame(pairs, columns=["a", "b", "dv"])
    if len(P):
        print(f"end_A == start_B pairs: {len(P)}; speed jump at the joint: median {P.dv.median():.2f} m/s, "
              f"< 1 m/s for {(P.dv < 1).mean()*100:.1f}%  (same lap if ~0)")
    # ---------------- 2. thumbnails ----------------
    print("===== 2. first/last frame thumbnails =====", flush=True)
    ftr = sorted(glob.glob(f"{a.data_dir}/train/**/*.mp4", recursive=True))
    fte = sorted(glob.glob(f"{a.data_dir}/validation/**/*.mp4", recursive=True))
    print(f"videos: {len(ftr)} train, {len(fte)} test")
    files = ftr + fte; split = ["train"] * len(ftr) + ["test"] * len(fte)
    if os.path.exists(a.out):
        z = np.load(a.out, allow_pickle=True); ids, F, L, sp = list(z["ids"]), z["F"], z["L"], list(z["split"])
        print(f"loaded {len(ids)} from {a.out}")
    else:
        ids, F, L, sp = [], [], [], []
        with Pool(a.workers) as pool:
            for i, (cid, f, l) in enumerate(pool.imap(ends, files, chunksize=8)):
                if f is not None:
                    ids.append(cid); F.append(f); L.append(l); sp.append(split[i])
                if (i + 1) % 2000 == 0:
                    print(f"  {i+1}/{len(files)} clips  {(time.time()-t0)/60:.1f} min", flush=True)
        F = np.stack(F); L = np.stack(L)
        np.savez(a.out, ids=np.array(ids), F=F, L=L, split=np.array(sp))
    sp = np.array(sp); ids = np.array(ids); pos = {c: i for i, c in enumerate(ids)}
    print(f"{len(ids)} clips ({(sp == 'train').sum()} train, {(sp == 'test').sum()} test)  {(time.time()-t0)/60:.1f} min")
    # ---------------- 3. links ----------------
    print("===== 3. links =====")
    # calibration: label-consecutive train pairs, and random pairs
    if len(P):
        pa = [pos[x] for x in P.a if x in pos]; pb = [pos[x] for x in P.b if x in pos]; m = min(len(pa), len(pb))
        ok = [(pos[x], pos[y]) for x, y in zip(P.a, P.b) if x in pos and y in pos]
        dpair = np.array([((L[i] - F[j]) ** 2).mean() for i, j in ok])
        print(f"label-consecutive train pairs: last(A)-first(B) distance median {np.median(dpair):.3f}, p90 {np.percentile(dpair, 90):.3f}")
    rng = np.random.default_rng(0); ri = rng.integers(0, len(ids), 5000); rj = rng.integers(0, len(ids), 5000)
    drand = ((L[ri] - F[rj]) ** 2).mean(1)
    print(f"random pairs: median {np.median(drand):.3f}, p1 {np.percentile(drand, 1):.3f}, p0.1 {np.percentile(drand, 0.1):.3f}")
    thr = min(np.percentile(drand, 0.1), np.percentile(dpair, 90) if len(P) else 1e9)
    print(f"link threshold: {thr:.3f}")
    for kind, Q, D in (("last->first (consecutive)", L, F), ("first->first (same start)", F, F), ("last->last (same end)", L, L)):
        best, arg = nn(Q, D, same=True)
        lk = best < thr
        out = []
        for qs in ("train", "test"):
            for ds in ("train", "test"):
                m = (sp == qs) & lk & (sp[arg] == ds)
                out.append(f"{qs}->{ds}: {m.sum()} ({100*m.sum()/max((sp == qs).sum(), 1):.1f}% of {qs})")
        print(f"  {kind:28s} " + " | ".join(out))
        if kind.startswith("last->first"):
            if len(P):
                lab = {(x, y) for x, y in zip(P.a, P.b)}
                tr_q = np.where((sp == "train") & lk & (sp[arg] == "train"))[0]
                hit = np.mean([(ids[i], ids[arg[i]]) in lab for i in tr_q]) if len(tr_q) else np.nan
                print(f"     train links that the labels confirm (end_A == start_B): {hit*100:.1f}%")
            pd.DataFrame(dict(a=ids, b=ids[arg], d=best, sa=sp, sb=sp[arg])).to_csv("../feats/clip_links_last_first.csv", index=False)
    print(f"done ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
