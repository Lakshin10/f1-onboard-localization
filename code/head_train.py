"""Cheap test of 'does learning help retrieval across sessions?' (CPU, cached descriptors).

Trains a small residual MLP on the frozen DINOv2 descriptors already on disk
(emb_cpu_*: [CLS, mean patch], 768-d) with the supervised contrastive place loss
(placelib.py): positives = same spot (< 8 m) in OTHER clips. Training frames:
seen circuits minus the grouped validation clips (session_split.py).

Prints recall@1 (< 25 m, same circuit) of grouped-validation frames against the
training bank, frozen vs learned, then writes projected descriptor files in the
embed.py format so retrieve.py can use them unchanged:
  ../feats/emb_head_train.npz, ../feats/emb_head_validation.npz
"""
import argparse
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from f1common import nfc
from placelib import PlaceSampler, frame_labels, recall_at1, supcon
from retrieve import load_emb


class Head(nn.Module):
    def __init__(self, d, h=1024, out=512):
        super().__init__()
        self.skip = nn.Linear(d, out, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, out))

    def forward(self, x):
        return F.normalize(self.skip(x) + self.mlp(x), dim=-1)


def project(net, X, bs=65536):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(net(torch.from_numpy(X[i:i + bs].astype(np.float32))).numpy().astype(np.float16))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--priors", default="../feats/priors_val.pkl")
    ap.add_argument("--train_emb", default="../feats/emb_cpu_train_s*of4.npz")
    ap.add_argument("--test_emb", default="../feats/emb_cpu_validation_s*of3.npz")
    ap.add_argument("--val_ids", default="../data/val_grp_ids.txt")
    ap.add_argument("--exclude_tracks", default="2025_hungarian,2025_canadian,2025_austrian")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--P", type=int, default=128)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--out_tag", default="head")
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(0)
    pri = pickle.load(open(a.priors, "rb"))
    E = load_emb(a.train_emb)
    X = E["emb"].astype(np.float32)
    ti, s, L, tracks = frame_labels(E, a.data_dir, pri)
    clips = E["clips"].astype(str); clip = E["clip"]
    val = set(l.strip() for l in open(a.val_ids) if l.strip())
    excl = {tracks.index(nfc(t)) for t in a.exclude_tracks.split(",") if t and nfc(t) in tracks}
    isval_clip = np.array([c in val for c in clips])
    lab = (ti >= 0) & np.isfinite(s) & ~np.isin(ti, list(excl))
    trn = lab & ~isval_clip[clip]
    vq = lab & isval_clip[clip]
    print(f"[head] frames: train {trn.sum():,}  grouped-val queries {vq.sum():,}", flush=True)
    r0 = recall_at1(X[vq], ti[vq], s[vq], X[trn], ti[trn], s[trn], L)
    print(f"[head] frozen descriptors: recall@1(<25 m) {r0[0]:.3f}  median error of same-circuit top-1 {r0[1]:.1f} m  "
          f"circuit top-1 {r0[2]:.3f}", flush=True)
    samp = PlaceSampler(ti, s, clip, np.where(trn)[0])
    net = Head(X.shape[1]); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    Lt = torch.from_numpy(L); best = (r0[0], None, 0); t0 = time.time()
    for step in range(1, a.steps + 1):
        net.train()
        b = samp.batch(a.P, a.K)
        z = net(torch.from_numpy(X[b]))
        loss, frac = supcon(z, torch.from_numpy(ti[b]).long(), torch.from_numpy(s[b]), Lt,
                            torch.from_numpy(clip[b]).long(), tau=a.tau)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 500 == 0 or step == a.steps:
            Zt = project(net, X[trn]); Zq = project(net, X[vq])
            r = recall_at1(Zq, ti[vq], s[vq], Zt, ti[trn], s[trn], L)
            print(f"[head] step {step}/{a.steps}  loss {loss.item():.3f}  recall@1 {r[0]:.3f} (frozen {r0[0]:.3f})  "
                  f"median err {r[1]:.1f} m  circuit {r[2]:.3f}  {(time.time()-t0)/60:.1f} min", flush=True)
            if r[0] > best[0]:
                best = (r[0], {k: v.clone() for k, v in net.state_dict().items()}, step)
    if best[1] is None:
        print(f"[head] no gain over the frozen descriptors -> not writing new files"); return
    net.load_state_dict(best[1])
    print(f"[head] best step {best[2]}: recall@1 {best[0]:.3f} vs frozen {r0[0]:.3f}", flush=True)
    for spec, name in ((a.train_emb, "train"), (a.test_emb, "validation")):
        Z = load_emb(spec) if name == "validation" else E
        np.savez(f"../feats/emb_{a.out_tag}_{name}.npz", emb=project(net, Z["emb"].astype(np.float32)),
                 clip=Z["clip"], t=Z["t"], clips=Z["clips"], dur=Z["dur"], model=f"{a.out_tag}")
        print(f"[head] wrote ../feats/emb_{a.out_tag}_{name}.npz", flush=True)


if __name__ == "__main__":
    main()
