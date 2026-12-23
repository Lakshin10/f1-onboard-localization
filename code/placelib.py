"""Shared pieces for training place descriptors (head_train.py, finetune_dino.py).

* frame labels: circuit + lap position s (m) of every training frame, from telemetry
* PlaceSampler: batches of P places x K frames, the K frames from DIFFERENT clips
  (other laps / sessions) so the descriptor learns what stays the same across them
* supcon: supervised contrastive loss; positives = same circuit, |ds| < pos_m, other
  clip; pairs closer than ign_m that are not positives are ignored (neither + nor -)
* recall_at1: share of query frames whose nearest bank frame is on the same circuit
  within thr m (the quantity retrieval needs), plus the median error of those hits
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from f1common import nfc


def frame_labels(E, data_dir, priors):
    tr = pd.read_csv(f"{data_dir}/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc)
    c2t = dict(zip(tr.clip_id, tr.track))
    clips = E["clips"].astype(str)
    tracks = sorted(priors["tracks"]); tix = {t: i for i, t in enumerate(tracks)}
    tel = pd.read_csv(f"{data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction"])
    tel = tel[tel.clip_id.isin(set(clips))].sort_values(["clip_id", "t_s"])
    g = tel.groupby("clip_id")
    n = len(E["t"]); ti = np.full(n, -1, np.int32); s = np.full(n, np.nan, np.float32)
    for ci, c in enumerate(clips):
        if c not in g.groups or c2t.get(c) not in tix:
            continue
        fr = np.where(E["clip"] == ci)[0]
        if not len(fr):
            continue
        tc = g.get_group(c)
        f = np.interp(E["t"][fr], tc.t_s.to_numpy(), tc.track_fraction.to_numpy())
        ti[fr] = tix[c2t[c]]
        s[fr] = priors["tracks"][c2t[c]]["geom"].frac_to_s(f)
    L = np.array([priors["tracks"][t]["geom"].L for t in tracks], np.float32)
    return ti, s, L, tracks


class PlaceSampler:
    def __init__(self, ti, s, clip, idx, bin_m=10.0, seed=0):
        self.rng = np.random.default_rng(seed)
        key = ti[idx].astype(np.int64) * 100000 + (s[idx] // bin_m).astype(np.int64)
        df = pd.DataFrame(dict(k=key, i=idx, c=clip[idx]))
        self.groups = [g[["i", "c"]].to_numpy() for _, g in df.groupby("k") if g.c.nunique() >= 2]
        print(f"[place] {len(self.groups):,} places with frames from >= 2 clips", flush=True)

    def batch(self, P, K):
        out = []
        for gi in self.rng.choice(len(self.groups), P, replace=False):
            g = self.groups[gi]
            cl = np.unique(g[:, 1])
            pick = self.rng.choice(cl, min(K, len(cl)), replace=False)
            for c in pick:
                rows = g[g[:, 1] == c][:, 0]
                out.append(self.rng.choice(rows))
        return np.array(out)


def supcon(z, ti, s, L, clip, tau=0.07, pos_m=8.0, ign_m=40.0):
    """z (B,d) normalised; ti, s, clip (B,) tensors; L per-circuit length tensor."""
    sim = z @ z.T / tau
    same_t = ti[:, None] == ti[None, :]
    ds = (s[:, None] - s[None, :]).abs()
    Lb = L[ti][:, None]
    ds = torch.minimum(ds, Lb - ds)
    same_c = clip[:, None] == clip[None, :]
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    pos = same_t & (ds < pos_m) & ~same_c
    ign = (same_t & (ds < ign_m) & ~pos) | same_c | eye
    logits = sim.masked_fill(ign, -1e4)
    logp = logits - torch.logsumexp(logits, 1, keepdim=True)
    npos = pos.sum(1)
    ok = npos > 0
    loss = -(logp * pos).sum(1)[ok] / npos[ok]
    return loss.mean(), ok.float().mean()


@torch.no_grad()
def recall_at1(qz, q_ti, q_s, bz, b_ti, b_s, L, thr=25.0, dev="cpu", chunk=4096):
    qz = torch.as_tensor(qz, dtype=torch.float32, device=dev)
    bz = torch.as_tensor(bz, dtype=torch.float32, device=dev)
    best = []
    for i in range(0, len(qz), chunk):
        best.append((qz[i:i + chunk] @ bz.T).argmax(1).cpu().numpy())
    j = np.concatenate(best)
    same = b_ti[j] == q_ti
    ds = np.abs(b_s[j] - q_s); ds = np.minimum(ds, L[q_ti] - ds)
    hit = same & (ds < thr)
    return float(hit.mean()), float(np.median(ds[same])) if same.any() else np.nan, float(same.mean())
