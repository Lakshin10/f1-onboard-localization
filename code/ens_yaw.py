"""Average yaw and log-speed files of several sequence models (same clip, same time grid).

  python ens_yaw.py --dirs ../feats/yaw_seq,../feats/yaw_seq_s1,../feats/yaw_seq_s2 --out_dir ../feats/yaw_ens
A clip is written when at least --min_models of the dirs have it.
"""
import argparse
import glob
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--min_models", type=int, default=2)
    a = ap.parse_args()
    dirs = [d for d in a.dirs.split(",") if d]
    os.makedirs(a.out_dir, exist_ok=True)
    ids = set()
    for d in dirs:
        ids |= {os.path.basename(f)[:-4] for f in glob.glob(os.path.join(d, "*.npz")) if not os.path.basename(f).startswith("_")}
    n = skipped = 0
    for k, c in enumerate(sorted(ids)):
        zs = [np.load(os.path.join(d, c + ".npz")) for d in dirs if os.path.exists(os.path.join(d, c + ".npz"))]
        if len(zs) < a.min_models:
            skipped += 1; continue
        m = min(len(z["yaw"]) for z in zs)
        yaw = np.mean([z["yaw"][:m] for z in zs], 0)
        spd = np.exp(np.mean([np.log(np.maximum(z["speed"][:m], 1.0)) for z in zs], 0))
        z0 = zs[0]
        np.savez_compressed(os.path.join(a.out_dir, c + ".npz"), t=z0["t"][: m + 1], yaw=yaw, ok=np.ones(m, bool),
                            n_raw_frames=z0["n_raw_frames"], native_fps=z0["native_fps"], speed=spd)
        n += 1
        if (k + 1) % 2000 == 0:
            print(f"[ens] {k+1}/{len(ids)}", flush=True)
    print(f"[ens] wrote {n} clips ({skipped} with < {a.min_models} models) -> {a.out_dir}")


if __name__ == "__main__":
    main()
