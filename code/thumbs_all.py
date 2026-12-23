"""Tiny scenery thumbnails of EVERY frame (train: all 50 fps frames; test: every 5th frame = 10 fps).

Band = rows 6%-45% of the frame (scenery above the car, below the logos), grey, 40x15, uint8.
-> <out_dir>/<clip_id>.npy  (n_frames, 600) uint8, frame k at t = k / fps * step
Used by efm.py to find frames of the SAME LAP in training clips (exact frame matches).
"""
import argparse
import glob
import os
import time
import multiprocessing as mp

import cv2
import numpy as np

TW, TH = 40, 15


def work(job):
    path, step, out_dir = job
    cid = os.path.basename(path)[:-4]; out = os.path.join(out_dir, cid + ".npy")
    if os.path.exists(out):
        return 0
    cap = cv2.VideoCapture(path); fr = []; k = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if k % step == 0:
            ok, im = cap.retrieve()
            if not ok:
                break
            h = im.shape[0]
            band = im[int(0.06 * h): int(0.45 * h)]
            g = cv2.cvtColor(cv2.resize(band, (TW, TH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            fr.append(g.ravel())
        k += 1
    cap.release()
    if fr:
        np.save(out, np.stack(fr).astype(np.uint8))
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--out_dir", default="../feats/thumbs")
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--only", choices=["all", "train", "test"], default="all")
    ap.add_argument("--test_step", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    jobs = []
    if a.only in ("all", "train"):
        jobs += [(f, 1, a.out_dir) for f in sorted(glob.glob(f"{a.data_dir}/train/**/*.mp4", recursive=True))]
    if a.only in ("all", "test"):
        jobs += [(f, a.test_step, a.out_dir) for f in sorted(glob.glob(f"{a.data_dir}/validation/**/*.mp4", recursive=True))]
    t0 = time.time(); n = 0
    print(f"[thumbs] {len(jobs)} clips", flush=True)
    with mp.get_context("fork").Pool(a.workers) as p:
        for i, _ in enumerate(p.imap_unordered(work, jobs, chunksize=4)):
            if (i + 1) % 1000 == 0:
                el = time.time() - t0
                print(f"[thumbs] {i+1}/{len(jobs)}  {el/60:.1f} min  ETA {el/(i+1)*(len(jobs)-i-1)/60:.1f} min", flush=True)
    print(f"[thumbs] done ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
