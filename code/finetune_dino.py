"""Fine-tune DINOv2 into a cross-session place descriptor (A100).

Input: frames from extract_frames.py (top crop, 518x98, 1 fps), labelled with
circuit + lap position from telemetry. The last --unfreeze blocks of DINOv2 and a
projection head ([CLS, mean patch] -> 512, L2) are trained with the supervised
contrastive place loss of placelib.py: positives = the same spot (< 8 m) seen in a
DIFFERENT clip (other lap / session), heavy photometric augmentation to mimic
other sessions. Seen circuits only; grouped-validation clips (session_split.py)
and the 3 simulated held-out circuits are never trained on.

Every --eval_every steps: recall@1 (< 25 m) of grouped-validation frames against
the training-frame bank; the best checkpoint is kept. At the end all train and
test frames are embedded into ../feats/emb_<tag>_{train,validation}.npz
(embed.py format), ready for retrieve.py.
"""
import argparse
import glob
import math
import os
import pickle
import time

import cv2
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from f1common import nfc
from placelib import PlaceSampler, frame_labels, recall_at1, supcon

cv2.setNumThreads(1)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_frames(pattern):
    files = [f for p in pattern.split("|") for f in sorted(glob.glob(p))]
    jpg, off, clip, t, clips, dur, base, coff = [], [np.zeros(1, np.int64)], [], [], [], [], 0, 0
    for f in files:
        z = np.load(f)
        jpg.append(z["jpg"]); o = z["off"]
        off.append(o[1:] + base); base += int(o[-1])
        clip.append(z["clip"] + coff); coff += len(z["clips"])
        t.append(z["t"]); clips.append(z["clips"].astype(str)); dur.append(z["dur"])
    print(f"[ft] {len(files)} frame shard(s) from {pattern}", flush=True)
    return dict(jpg=np.concatenate(jpg), off=np.concatenate(off), clip=np.concatenate(clip), t=np.concatenate(t),
                clips=np.concatenate(clips), dur=np.concatenate(dur))


def decode(D, i):
    o = D["off"]
    return cv2.imdecode(D["jpg"][o[i]:o[i + 1]], cv2.IMREAD_COLOR)


def augment(im, rng):
    x = im.astype(np.float32) / 255.0
    x = x * rng.uniform(0.65, 1.35)                                   # brightness
    m = x.mean(); x = (x - m) * rng.uniform(0.65, 1.35) + m             # contrast
    g = x.mean(2, keepdims=True); x = g + (x - g) * rng.uniform(0.6, 1.4)  # saturation
    x = x * rng.uniform(0.9, 1.1, size=(1, 1, 3)).astype(np.float32)                    # white balance
    x = np.clip(x, 0, 1) ** rng.uniform(0.75, 1.33)                     # gamma
    if rng.random() < 0.25:
        k = int(rng.choice([3, 5])); x = cv2.GaussianBlur(x, (k, k), 0)
    h, w = x.shape[:2]
    sc = rng.uniform(1.0, 1.12); dx = rng.uniform(-0.06, 0.06) * w; dy = rng.uniform(-0.08, 0.08) * h
    M = np.float32([[sc, 0, (1 - sc) * w / 2 + dx], [0, sc, (1 - sc) * h / 2 + dy]])
    x = cv2.warpAffine(x, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    if rng.random() < 0.3:
        x = x + rng.normal(0, 0.02, x.shape).astype(np.float32)
    return np.clip(x, 0, 1).astype(np.float32)


def to_tensor(x_bgr01):
    x = (cv2.cvtColor(x_bgr01, cv2.COLOR_BGR2RGB) - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).astype(np.float32))


class FrameDS(Dataset):
    def __init__(self, D, aug):
        self.D, self.aug = D, aug

    def __len__(self):
        return len(self.D["t"])

    def __getitem__(self, i):
        im = decode(self.D, i)
        if self.aug:
            rng = np.random.default_rng((i * 7919 + int(time.time() * 1e6)) % (2 ** 32))
            x = augment(im, rng)
        else:
            x = im.astype(np.float32) / 255.0
        return to_tensor(x), i


class PlaceBatches(Sampler):
    def __init__(self, samp, P, K, steps):
        self.samp, self.P, self.K, self.steps = samp, P, K, steps

    def __iter__(self):
        for _ in range(self.steps):
            yield self.samp.batch(self.P, self.K).tolist()

    def __len__(self):
        return self.steps


class PlaceNet(nn.Module):
    def __init__(self, arch, unfreeze, out=512):
        super().__init__()
        self.bb = torch.hub.load("facebookresearch/dinov2", arch)
        for p in self.bb.parameters():
            p.requires_grad = False
        for blk in self.bb.blocks[-unfreeze:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in self.bb.norm.parameters():
            p.requires_grad = True
        d = self.bb.embed_dim
        self.head = nn.Linear(2 * d, out)

    def forward(self, x):
        o = self.bb.forward_features(x)
        h = torch.cat([F.normalize(o["x_norm_clstoken"], dim=-1), F.normalize(o["x_norm_patchtokens"].mean(1), dim=-1)], -1)
        return F.normalize(self.head(h), dim=-1)


@torch.no_grad()
def embed(net, D, idx, dev, bs=512, workers=10):
    net.eval()
    sub = torch.utils.data.Subset(FrameDS(D, aug=False), idx)
    dl = DataLoader(sub, batch_size=bs, num_workers=workers, shuffle=False)
    out = []
    for x, _ in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(net(x.to(dev, non_blocking=True)).float().cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--priors", default="../feats/priors_val.pkl")
    ap.add_argument("--train_frames", default="../feats/frames/train_s*.npz")
    ap.add_argument("--test_frames", default="../feats/frames/validation_s*.npz")
    ap.add_argument("--val_ids", default="../data/val_grp_ids.txt")
    ap.add_argument("--exclude_tracks", default="2025_hungarian,2025_canadian,2025_austrian")
    ap.add_argument("--arch", default="dinov2_vitb14")
    ap.add_argument("--unfreeze", type=int, default=4)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--P", type=int, default=64)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--lr_bb", type=float, default=1e-5)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--tag", default="ft")
    ap.add_argument("--pseudo", default="", help="rows csv (clip_id, track, fraction_start, fraction_end) used as pseudo labels")
    ap.add_argument("--pseudo_yaw", default="", help="yaw/speed dir for the pseudo clips (learned cumulative distance)")
    ap.add_argument("--pseudo_frames", default="", help="extra frame shards holding the pseudo clips (e.g. test frames)")
    ap.add_argument("--pseudo_boost", type=int, default=3, help="repeat pseudo-labelled places this many times in the sampler")
    ap.add_argument("--init", default="", help="checkpoint to start from")
    ap.add_argument("--keep_last", action="store_true", help="keep the last checkpoint (not the best seen-val recall)")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)
    pri = pickle.load(open(a.priors, "rb"))
    D = load_frames(a.train_frames + ("|" + a.pseudo_frames if a.pseudo_frames else ""))
    ti, s, L, tracks = frame_labels(D, a.data_dir, pri)
    pseudo = np.zeros(len(ti), bool)
    if a.pseudo:
        from speed_span import speed_curve
        pr = pd.read_csv(a.pseudo, encoding="utf-8"); pr["track"] = pr.track.map(nfc)
        cpos = {c: i for i, c in enumerate(D["clips"].astype(str))}
        npc = 0
        for _, r in pr.iterrows():
            if r.clip_id not in cpos or r.track not in tracks:
                continue
            sc = speed_curve(a.pseudo_yaw, r.clip_id)
            if sc is None:
                continue
            tt, cum, dur = sc
            Lt = float(L[tracks.index(r.track)]); Dd = float(np.interp(dur, tt, cum))
            k = (r.fraction_end - r.fraction_start) * Lt / Dd if Dd > 1 else 1.0
            if not (0.85 < k < 1.15):
                continue
            fr = np.where(D["clip"] == cpos[r.clip_id])[0]
            fr = fr[D["t"][fr] <= dur]
            ti[fr] = tracks.index(r.track)
            s[fr] = (r.fraction_start * Lt + k * np.interp(D["t"][fr], tt, cum)) % Lt
            pseudo[fr] = True; npc += 1
        print(f"[ft] pseudo labels: {npc} clips, {pseudo.sum():,} frames from {a.pseudo}", flush=True)
    clips = D["clips"]; clip = D["clip"]
    val = set(l.strip() for l in open(a.val_ids) if l.strip())
    excl = [tracks.index(nfc(t)) for t in a.exclude_tracks.split(",") if t and nfc(t) in tracks]
    isval = np.array([c in val for c in clips])[clip]
    lab = (ti >= 0) & np.isfinite(s) & (~np.isin(ti, excl) | pseudo)
    trn = np.where(lab & ~isval)[0]; vq = np.where(lab & isval)[0]
    print(f"[ft] frames: train {len(trn):,}  grouped-val queries {len(vq):,}  ({len(D['t']):,} total)", flush=True)
    samp = PlaceSampler(ti, s, clip, trn)
    if pseudo.any() and a.pseudo_boost > 1:
        pg = [g for g in samp.groups if pseudo[g[0, 0]]]
        samp.groups += pg * (a.pseudo_boost - 1)
        print(f"[ft] sampler: {len(pg):,} pseudo-labelled places x{a.pseudo_boost} -> {len(samp.groups):,} places", flush=True)
    net = PlaceNet(a.arch, a.unfreeze).to(dev)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev))
        print(f"[ft] initialised from {a.init}", flush=True)
    bb_params = [p for p in net.bb.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": bb_params, "lr": a.lr_bb}, {"params": net.head.parameters(), "lr": a.lr_head}],
                            weight_decay=0.05)
    warm = 200
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: min(1.0, (st + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(st, a.steps) / a.steps)))
    dl = DataLoader(FrameDS(D, aug=True), batch_sampler=PlaceBatches(samp, a.P, a.K, a.steps),
                    num_workers=a.workers, pin_memory=True, persistent_workers=True)
    Lt = torch.from_numpy(L).to(dev); ti_t = torch.from_numpy(ti).long(); s_t = torch.from_numpy(s); cl_t = torch.from_numpy(clip).long()
    best = (-1.0, None, 0); t0 = time.time()
    ck = f"../feats/{a.tag}_best.pt"
    for step, (x, i) in enumerate(dl, 1):
        net.train()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = net(x.to(dev, non_blocking=True))
        loss, frac = supcon(z.float(), ti_t[i].to(dev), s_t[i].to(dev), Lt, cl_t[i].to(dev), tau=a.tau)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 50 == 0:
            el = time.time() - t0
            print(f"[ft] step {step}/{a.steps}  loss {loss.item():.3f}  pos-frac {frac.item():.2f}  "
                  f"{el/60:.1f} min  ETA {el/step*(a.steps-step)/60:.1f} min", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            Zb = embed(net, D, trn, dev, workers=a.workers); Zq = embed(net, D, vq, dev, workers=a.workers)
            r = recall_at1(Zq, ti[vq], s[vq], Zb, ti[trn], s[trn], L, dev=dev)
            print(f"[ft] EVAL step {step}: grouped-val recall@1(<25 m) {r[0]:.3f}  median err {r[1]:.1f} m  "
                  f"circuit top-1 {r[2]:.3f}", flush=True)
            if r[0] > best[0] or a.keep_last:
                best = (r[0], step, None)
                torch.save(net.state_dict(), ck)
    print(f"[ft] best grouped-val recall@1 {best[0]:.3f} at step {best[1]} -> {ck}", flush=True)
    net.load_state_dict(torch.load(ck, map_location=dev))
    for spec, name, Dx in ((a.train_frames, "train", None if a.pseudo_frames else D), (a.test_frames, "validation", None)):
        Dx = Dx if Dx is not None else load_frames(spec)
        Z = embed(net, Dx, np.arange(len(Dx["t"])), dev, workers=a.workers)
        out = f"../feats/emb_{a.tag}_{name}.npz"
        np.savez(out, emb=Z.astype(np.float16), clip=Dx["clip"], t=Dx["t"], clips=Dx["clips"], dur=Dx["dur"], model=a.arch)
        print(f"[ft] wrote {out} {Z.shape}", flush=True)


if __name__ == "__main__":
    main()
