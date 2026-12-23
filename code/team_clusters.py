"""Car-appearance clusters (team livery + helmet) for every clip, unsupervised.

The lower part of every onboard frame shows the car (livery) and the driver's helmet/number. One middle frame per
clip, crop rows 55-100% x columns 15-85%, frozen DINOv2-S CLS embedding, k-means -> clip_id, cluster.
Each team has its own fixed gear ratios and power unit, so the audio->speed mapping differs by team: the cluster id is
fed to the audio speed model (learn_seq.py --team_csv).
"""
import argparse
import glob
import os
import time
import multiprocessing as mp

import cv2
import numpy as np
import pandas as pd


def mid_crop(path):
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(path); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(n // 2, 0)); ok, im = cap.read(); cap.release()
    if not ok:
        return os.path.basename(path)[:-4], None
    h, w = im.shape[:2]
    c = im[int(0.55 * h):, int(0.15 * w): int(0.85 * w)]
    c = cv2.resize(c, (224, 112), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    return os.path.basename(path)[:-4], c


def kmeans(X, k, iters=50, seed=0):
    rng = np.random.default_rng(seed)
    C = [X[rng.integers(len(X))]]                        # k-means++ initialisation
    for _ in range(k - 1):
        d = np.min(((X[:, None, :] - np.array(C)[None]) ** 2).sum(2), 1)
        C.append(X[rng.choice(len(X), p=d / d.sum())])
    C = np.array(C)
    for _ in range(iters):
        d = ((X ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None] - 2 * X @ C.T)
        lab = d.argmin(1)
        for j in range(k):
            m = lab == j
            C[j] = X[m].mean(0) if m.any() else X[rng.integers(len(X))]
    return lab, d.min(1).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default="../feats/team_k20.csv")
    ap.add_argument("--stage", choices=["all", "crops", "embed"], default="all")
    ap.add_argument("--crops", default="../feats/team_crops.npz")
    a = ap.parse_args()
    t0 = time.time()
    if a.stage == "embed":
        z = np.load(a.crops, allow_pickle=True); res = list(zip(z["ids"], z["X"]))
        print(f"[team] loaded {len(res)} crops from {a.crops}", flush=True)
    else:
        res = None
    files = sorted(glob.glob(f"{a.data_dir}/train/**/*.mp4", recursive=True)) + sorted(glob.glob(f"{a.data_dir}/validation/**/*.mp4", recursive=True))
    if res is None:
        res = []
    with mp.get_context("fork").Pool(a.workers if a.stage != "embed" else 1) as p:   # torch is imported only after the pool is closed
        for i, r in enumerate(p.imap(mid_crop, files if a.stage != "embed" else [], chunksize=16)):
            if r[1] is not None:
                res.append(r)
            if (i + 1) % 2000 == 0:
                el = time.time() - t0
                print(f"[team] {i+1}/{len(files)} crops  {el/60:.1f} min  ETA {el/(i+1)*(len(files)-i-1)/60:.1f} min", flush=True)
    print(f"[team] {len(res)} crops ({(time.time()-t0)/60:.1f} min)", flush=True)
    if a.stage == "crops":
        np.savez(a.crops, ids=np.array([r[0] for r in res]), X=np.stack([r[1] for r in res]))
        print(f"[team] crops -> {a.crops}"); return
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]; std = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]
    E = []
    with torch.no_grad():
        for i in range(0, len(res), 256):
            x = torch.from_numpy(np.stack([r[1] for r in res[i:i + 256]])).to(dev).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            e = net(x); E.append(torch.nn.functional.normalize(e, dim=1).cpu().numpy())
    E = np.concatenate(E).astype(np.float32)
    print(f"[team] embeddings {E.shape} ({(time.time()-t0)/60:.1f} min)", flush=True)
    best = None
    for seed in range(4):
        lab, inertia = kmeans(E, a.k, seed=seed)
        if best is None or inertia < best[1]:
            best = (lab, inertia)
    lab = best[0]
    ids = [r[0] for r in res]
    tr = set(pd.read_csv(f"{a.data_dir}/train.csv").clip_id)
    D = pd.DataFrame(dict(clip_id=ids, cluster=lab, split=["train" if c in tr else "test" for c in ids]))
    D[["clip_id", "cluster"]].to_csv(a.out, index=False)
    print(D.groupby("cluster").split.value_counts().unstack(fill_value=0).to_string())
    print(f"[team] -> {a.out}  ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
