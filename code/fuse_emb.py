"""Fuse two frame-embedding sets (e.g. frozen DINOv2-S + fine-tuned DINOv2-B) into one npz for bank_align.py.

Per clip, every frame of A is paired with the nearest-in-time frame of B (within --tol s); the fused descriptor is
[sqrt(1 - wb) * a/|a|, sqrt(wb) * b/|b|], so its cosine = (1 - wb) cos_A + wb cos_B. Only clips in --rows are kept.
"""
import argparse

import numpy as np
import pandas as pd

from retrieve import load_emb

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
ap.add_argument("--wb", type=float, default=0.5)
ap.add_argument("--rows", required=True, help="csv with the clip_ids to keep")
ap.add_argument("--tol", type=float, default=0.6)
ap.add_argument("--out", required=True)
a = ap.parse_args()
keep = set(pd.read_csv(a.rows, encoding="utf-8").clip_id.astype(str))
A, B = load_emb(a.a), load_emb(a.b)
pb = {c: i for i, c in enumerate(B["clips"])}
gB = pd.Series(np.arange(len(B["clip"]))).groupby(B["clip"]).apply(np.array).to_dict()
gA = pd.Series(np.arange(len(A["clip"]))).groupby(A["clip"]).apply(np.array).to_dict()
emb, clip, t, clips, dur = [], [], [], [], []
for i, c in enumerate(A["clips"]):
    if c not in keep or c not in pb or i not in gA or pb[c] not in gB:
        continue
    ia, ib = gA[i], gB[pb[c]]
    ta, tb = A["t"][ia].astype(float), B["t"][ib].astype(float)
    j = np.abs(ta[:, None] - tb[None, :]).argmin(1)
    ok = np.abs(ta - tb[j]) <= a.tol
    if not ok.any():
        continue
    xa = A["emb"][ia[ok]].astype(np.float32); xb = B["emb"][ib[j[ok]]].astype(np.float32)
    xa /= np.maximum(np.linalg.norm(xa, axis=1, keepdims=True), 1e-6); xb /= np.maximum(np.linalg.norm(xb, axis=1, keepdims=True), 1e-6)
    emb.append(np.concatenate([np.sqrt(1 - a.wb) * xa, np.sqrt(a.wb) * xb], 1).astype(np.float16))
    clip.append(np.full(ok.sum(), len(clips))); t.append(ta[ok]); clips.append(c); dur.append(A["dur"][i])
np.savez(a.out, emb=np.concatenate(emb), clip=np.concatenate(clip), t=np.concatenate(t), clips=np.array(clips), dur=np.array(dur))
print(f"[fuse] {len(clips)} of {len(keep)} clips, {sum(len(x) for x in emb):,} frames, dim {emb[0].shape[1]}, wb {a.wb} -> {a.out}")
