"""Decode clips once and store the top-crop frames as JPEG (input for finetune_dino.py).

Same sampling and crop as embed.py (top --crop of the frame, broadcast logos
blanked, resized to --width x --height), so a fine-tuned model sees exactly what
the retrieval descriptors saw. One npz per shard:
  jpg (uint8 buffer), off (int64 offsets), clip (int32 frame -> clip index), t (s),
  clips (str), dur (s)

  python extract_frames.py --data_dir ../data --split train --shard 0 --nshards 8 --out ../feats/frames/train_s0of8.npz
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np
from torch.utils.data import DataLoader, Dataset

cv2.setNumThreads(1)


class ClipJPG(Dataset):
    def __init__(self, paths, fps, crop, w, h, q):
        self.paths, self.fps, self.crop, self.w, self.h, self.q = paths, fps, crop, w, h, q

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        cid = os.path.splitext(os.path.basename(p))[0]
        cap = cv2.VideoCapture(p)
        native = cap.get(cv2.CAP_PROP_FPS) or 50.0
        step = max(1, int(round(native / self.fps)))
        jp, times, k = [], [], 0
        while True:
            if not cap.grab():
                break
            if k % step == 0:
                ok, fr = cap.retrieve()
                if not ok:
                    break
                H, W = fr.shape[:2]
                fr = fr[: int(self.crop * H)].copy()
                lh, lw = int(0.12 * H), int(0.20 * W)
                fr[:lh, :lw] = 0
                fr[:lh, W - lw:] = 0
                fr = cv2.resize(fr, (self.w, self.h), interpolation=cv2.INTER_AREA)
                jp.append(cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, self.q])[1].tobytes())
                times.append(k / native)
            k += 1
        cap.release()
        return cid, jp, np.array(times, np.float32), (k - 1) / native if k > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--crop", type=float, default=0.33)
    ap.add_argument("--width", type=int, default=518)
    ap.add_argument("--height", type=int, default=98)
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(a.data_dir, a.split, "*.mp4")))[a.shard::a.nshards]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    print(f"[frames] {len(paths)} clips from {a.split} (shard {a.shard}/{a.nshards}), {a.fps} fps", flush=True)
    dl = DataLoader(ClipJPG(paths, a.fps, a.crop, a.width, a.height, a.quality), batch_size=None,
                    num_workers=a.workers, prefetch_factor=4 if a.workers else None)
    bufs, offs, cidx, ts, clips, durs, pos = [], [0], [], [], [], [], 0
    t0 = time.time()
    for j, (cid, jp, times, dur) in enumerate(dl):
        clips.append(cid); durs.append(dur)
        for b in jp:
            bufs.append(np.frombuffer(b, np.uint8)); pos += len(b); offs.append(pos)
        cidx.append(np.full(len(jp), j, np.int32)); ts.append(times)
        if (j + 1) % 200 == 0 or j + 1 == len(paths):
            el = time.time() - t0
            print(f"[frames] {j+1}/{len(paths)}  elapsed {el/60:.1f} min  ETA {el/(j+1)*(len(paths)-j-1)/60:.1f} min", flush=True)
    tmp = a.out[:-4] + ".tmp.npz"   # write then rename, so a reader never sees a half-written shard
    np.savez(tmp, jpg=np.concatenate(bufs), off=np.array(offs, np.int64), clip=np.concatenate(cidx),
             t=np.concatenate(ts), clips=np.array(clips), dur=np.array(durs, np.float32))
    os.replace(tmp, a.out)
    print(f"[frames] saved {len(offs)-1:,} frames ({pos/1e9:.2f} GB) -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
