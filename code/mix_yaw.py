"""Combine yaw from one model set and speed from another (same flow-step grid) into one dir.

  python mix_yaw.py --yaw_dir ../feats/yaw_ens --speed_dir ../feats/yaw_seq_a --out_dir ../feats/yaw_mix
Clips missing from speed_dir keep their own speed; clips missing from yaw_dir are skipped.
"""
import argparse
import glob
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaw_dir", required=True)
    ap.add_argument("--speed_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    n = m = 0
    for f in glob.glob(os.path.join(a.yaw_dir, "*.npz")):
        c = os.path.basename(f)
        if c.startswith("_"):
            continue
        z = dict(np.load(f))
        g = os.path.join(a.speed_dir, c)
        if os.path.exists(g):
            s = np.load(g)["speed"]
            k = min(len(s), len(z["speed"]))
            z["speed"] = np.concatenate([s[:k], z["speed"][k:]]); m += 1
        np.savez_compressed(os.path.join(a.out_dir, c), **z); n += 1
    print(f"[mix] {n} clips, {m} with speed from {a.speed_dir} -> {a.out_dir}")


if __name__ == "__main__":
    main()
