"""Frame embeddings for appearance retrieval (GPU).

Samples frames at --fps from every clip of a split, keeps the top --crop of
the image (scenery above the car; the car itself would make embeddings
cluster by team livery instead of by place), blanks the broadcast logos,
and embeds with DINOv2. Descriptor = [CLS, mean patch token], L2-normalised.

  python embed.py --data_dir ../data --split train      --out ../feats/emb_train.npz
  python embed.py --data_dir ../data --split validation --out ../feats/emb_validation.npz

--model: hub:dinov2_vitb14 (torch.hub, default) | timm:<name> | random (pipeline test)
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

cv2.setNumThreads(1)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class ClipDS(Dataset):
    def __init__(self, paths, fps, crop, out_w, out_h):
        self.paths, self.fps, self.crop, self.ow, self.oh = paths, fps, crop, out_w, out_h

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        cid = os.path.splitext(os.path.basename(p))[0]
        cap = cv2.VideoCapture(p)
        native = cap.get(cv2.CAP_PROP_FPS) or 50.0
        step = max(1, int(round(native / self.fps)))
        imgs, times, k = [], [], 0
        while True:
            if not cap.grab():
                break
            if k % step == 0:
                ok, fr = cap.retrieve()
                if not ok:
                    break
                H, W = fr.shape[:2]
                fr = fr[: int(self.crop * H)].copy()
                lh, lw = int(0.12 * H), int(0.20 * W)       # broadcast logos
                fr[:lh, :lw] = 0
                fr[:lh, W - lw:] = 0
                fr = cv2.resize(fr, (self.ow, self.oh), interpolation=cv2.INTER_AREA)
                fr = (cv2.cvtColor(fr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - MEAN) / STD
                imgs.append(fr.transpose(2, 0, 1))
                times.append(k / native)
            k += 1
        cap.release()
        dur = (k - 1) / native if k > 1 else 0.0
        x = torch.from_numpy(np.stack(imgs)) if imgs else torch.zeros(0, 3, self.oh, self.ow)
        return cid, np.array(times, np.float32), x, dur


class RandomModel(torch.nn.Module):
    """Pipeline test only: fixed random projection of a downsampled image."""

    def __init__(self, dim=256):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.register_buffer("P", torch.randn(3 * 8 * 32, dim, generator=g))

    def forward(self, x):
        z = torch.nn.functional.adaptive_avg_pool2d(x, (8, 32)).flatten(1)
        return z @ self.P


def load_model(name, device):
    if name == "random":
        return RandomModel().to(device).eval(), "random"
    if name.startswith("hub:"):
        m = torch.hub.load("facebookresearch/dinov2", name[4:])
        return m.to(device).eval(), "hub"
    if name.startswith("timm:"):
        import timm
        m = timm.create_model(name[5:], pretrained=True, num_classes=0, dynamic_img_size=True)
        return m.to(device).eval(), "timm"
    raise ValueError(name)


@torch.no_grad()
def describe(model, kind, x):
    if kind == "random":
        d = model(x)
    elif kind == "hub":
        o = model.forward_features(x)
        cls, pt = o["x_norm_clstoken"], o["x_norm_patchtokens"]
        d = torch.cat([torch.nn.functional.normalize(cls, dim=-1),
                       torch.nn.functional.normalize(pt.mean(1), dim=-1)], -1)
    else:
        tok = model.forward_features(x)
        npt = getattr(model, "num_prefix_tokens", 1)
        d = torch.cat([torch.nn.functional.normalize(tok[:, 0], dim=-1),
                       torch.nn.functional.normalize(tok[:, npt:].mean(1), dim=-1)], -1)
    return torch.nn.functional.normalize(d.float(), dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--crop", type=float, default=0.33, help="keep this top fraction of the frame")
    ap.add_argument("--width", type=int, default=644, help="multiple of 14")
    ap.add_argument("--height", type=int, default=126, help="multiple of 14")
    ap.add_argument("--model", default="hub:dinov2_vitb14")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0, help="CPU torch threads (0 = default)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and a.threads:
        torch.set_num_threads(a.threads)
    paths = sorted(glob.glob(os.path.join(a.data_dir, a.split, "*.mp4")))[a.shard::a.nshards]
    if a.limit:
        paths = paths[:a.limit]
    model, kind = load_model(a.model, dev)
    print(f"[embed] {len(paths)} clips from {a.split}, model {a.model} on {dev}, "
          f"input {a.width}x{a.height}, {a.fps} fps", flush=True)
    dl = DataLoader(ClipDS(paths, a.fps, a.crop, a.width, a.height), batch_size=None,
                    num_workers=a.workers, prefetch_factor=4 if a.workers else None)
    embs, cidx, ts, clips, durs = [], [], [], [], []
    t0 = time.time()
    for j, (cid, times, x, dur) in enumerate(dl):
        clips.append(cid); durs.append(dur)
        if len(x):
            with torch.inference_mode(), torch.autocast(dev, dtype=torch.float16 if dev == "cuda" else torch.bfloat16,
                                                        enabled=(dev == "cuda")):
                d = describe(model, kind, x.to(dev, non_blocking=True))
            embs.append(d.half().cpu().numpy())
            cidx.append(np.full(len(x), j, np.int32)); ts.append(times)
        if (j + 1) % 200 == 0 or j + 1 == len(paths):
            el = time.time() - t0
            print(f"[embed] {j+1}/{len(paths)} ({100*(j+1)/len(paths):.1f}%)  elapsed {el/60:.1f} min  "
                  f"ETA {el/(j+1)*(len(paths)-j-1)/60:.1f} min", flush=True)
    E = np.concatenate(embs)
    np.savez(a.out, emb=E, clip=np.concatenate(cidx), t=np.concatenate(ts),
             clips=np.array(clips), dur=np.array(durs, np.float32), model=a.model)
    print(f"[embed] saved {E.shape} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
