"""Sequence model for per-step yaw and speed (overnight training experiment).

learn_yaw.py's HGB sees one step plus a +-ctx window of 9 global features. Here a
dilated 1-D CNN reads the whole clip (all 159 per-step flow features), receptive
field about +-2.5 s, and predicts per-step yaw and log speed jointly. Besides the
per-step losses it is trained on the integrated heading (cumsum) error, which is
what the map matcher actually consumes.

Same protocol and output as learn_yaw.py:
  * eval model trained without the validation clips and without --holdout_tracks;
    it writes the validation-clip yaw files and prints the same tables, so the
    numbers compare directly with the HGB rows (ctx12: 7.5 deg all, 10.6 deg held-out);
  * a small config grid picks the setup; the best one is refitted on all training
    clips and writes the test-clip files.
  * output: <out_dir>/<clip>.npz with t, yaw, ok, n_raw_frames, native_fps, speed.

  python learn_seq.py --data_dir ../data --feat_train_dir ../feats/flowfeat/train \
     --feat_test_dir ../feats/flowfeat/validation --val_ids ../data/val_ids.txt \
     --holdout_tracks 2025_hungarian,2025_canadian,2025_austrian --out_dir ../feats/yaw_seq
"""
import argparse
import copy
import glob
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from f1common import nfc
from learn_yaw import heading_metrics, load_feats


# ---------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, C, d, k, p):
        super().__init__()
        self.conv = nn.Conv1d(C, C, k, padding=d * (k - 1) // 2, dilation=d)
        self.norm = nn.LayerNorm(C)
        self.pw = nn.Conv1d(C, C, 1)
        self.drop = nn.Dropout(p)

    def forward(self, x, m):
        h = self.conv(x)
        h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        return (x + self.pw(self.drop(F.gelu(h)))) * m


class Net(nn.Module):
    def __init__(self, fin, C, dil, k, p):
        super().__init__()
        self.inp = nn.Conv1d(fin, C, 1)
        self.blocks = nn.ModuleList([Block(C, d, k, p) for d in dil])
        self.out = nn.Conv1d(C, 2, 1)

    def forward(self, x, m):  # x (B,F,T), m (B,1,T)
        h = F.gelu(self.inp(x)) * m
        for b in self.blocks:
            h = b(h, m)
        return self.out(h)  # (B,2,T): yaw (deg/step), log speed


# ---------------------------------------------------------------- data
# left-right mirror of a flow-feature step (flowfeat.py layout: 15 globals, then cu, cv, frac on a 6x8 grid):
# x -> -x flips horizontal flow and the yaw / roll rates; yaw target -> -yaw, speed unchanged
_GR, _GC = 6, 8
_cell = np.array([r * _GC + (_GC - 1 - c) for r in range(_GR) for c in range(_GC)])
MIRROR_PERM = np.concatenate([np.arange(15), 15 + _cell, 63 + _cell, 111 + _cell])
MIRROR_SIGN = np.ones(159, np.float32)
MIRROR_SIGN[[1, 2, 3, 4, 10, 11, 12, 13]] = -1
MIRROR_SIGN[15:63] = -1


DEV = "cpu"
AUDIO_DIR = None
AUDIO_DIM = 384


def add_audio(clips, audio_dir):
    """append per-step audio features (audio_feats.py) to X, mapped to the flow step centres."""
    n_ok = 0
    for c, r in clips.items():
        mid = 0.5 * (r["t"][1:] + r["t"][:-1])[: len(r["X"])] - r["t"][0]
        A = np.zeros((len(r["X"]), AUDIO_DIM), np.float32)
        f = os.path.join(audio_dir, c + ".npz")
        if os.path.exists(f):
            z = np.load(f)
            idx = np.clip(np.round((mid - z["t"][0]) / 0.04).astype(int), 0, len(z["t"]) - 1)
            A = z["A"][idx].astype(np.float32); n_ok += 1
        r["X"] = np.concatenate([r["X"], A], 1)
    print(f"[seq] audio features for {n_ok}/{len(clips)} clips", flush=True)


TEAM = None   # clip_id -> cluster id (car livery / helmet clusters, team_clusters.py)


def add_team(clips):
    """append a one-hot of the clip's car-appearance cluster (constant over the clip) to X."""
    if TEAM is None:
        return
    k = int(max(TEAM.values())) + 1; n = 0
    for c, r in clips.items():
        oh = np.zeros((len(r["X"]), k), np.float32)
        if c in TEAM:
            oh[:, int(TEAM[c])] = 1.0; n += 1
        r["X"] = np.concatenate([r["X"], oh], 1)
    print(f"[seq] team one-hot ({k} clusters) for {n}/{len(clips)} clips", flush=True)


def mirror_arrays(fdim):
    perm = np.concatenate([MIRROR_PERM, np.arange(159, fdim)])
    sign = np.concatenate([MIRROR_SIGN, np.ones(fdim - 159, np.float32)])
    return perm, sign


def make_batch(clips, ids, mu, sd, with_y=True, flip=None):
    T = max(len(clips[c]["X"]) for c in ids)
    B, Fdim = len(ids), clips[ids[0]]["X"].shape[1]
    x = np.zeros((B, Fdim, T), np.float32); m = np.zeros((B, 1, T), np.float32)
    y = np.zeros((B, T), np.float32); lv = np.zeros((B, T), np.float32)
    for i, c in enumerate(ids):
        r = clips[c]; n = len(r["X"])
        X = r["X"]
        if flip is not None and flip[i]:
            pm, sg = mirror_arrays(X.shape[1])
            X = X[:, pm] * sg
        x[i, :, :n] = np.clip((X - mu) / sd, -10, 10).T
        m[i, 0, :n] = 1
        if with_y:
            y[i, :n] = -r["y"] if (flip is not None and flip[i]) else r["y"]
            lv[i, :n] = np.log(np.maximum(r["v"], 5.0))
    return [torch.from_numpy(a) for a in (x, m, y, lv)]


def predict(net, clips, ids, mu, sd, bs=64):
    net.eval(); out = {}
    order = sorted(ids, key=lambda c: len(clips[c]["X"]))
    with torch.no_grad():
        for k in range(0, len(order), bs):
            b = order[k:k + bs]
            x, m, _, _ = make_batch(clips, b, mu, sd, with_y=False)
            o = net(x.to(DEV), m.to(DEV)).float().cpu().numpy()
            for i, c in enumerate(b):
                n = len(clips[c]["X"])
                out[c] = (o[i, 0, :n].astype(np.float64), np.exp(o[i, 1, :n]).astype(np.float64))
    return out


def evaluate(pred, clips, groups):
    rows = []
    for g, ids in groups.items():
        if not ids:
            continue
        hm = heading_metrics([pred[c][0] for c in ids], [clips[c]["y"] for c in ids])
        mae = np.mean(np.concatenate([np.abs(pred[c][1] - clips[c]["v"]) for c in ids]))
        dist = [(clips[c]["v"] * clips[c]["dt"]).sum() for c in ids]
        derr = [abs((pred[c][1] * clips[c]["dt"]).sum() - d) for c, d in zip(ids, dist)]
        drel = [e / max(d, 1) for e, d in zip(derr, dist)]
        rows.append(dict(group=g, n=len(ids), **hm, speed_mae=mae, dist_err_med=np.median(derr),
                         dist_rel_med=np.median(drel), dist_err_p90=np.percentile(derr, 90)))
    return pd.DataFrame(rows).set_index("group")


def train(cfg, clips, tr_ids, mu, sd, epochs, val=None, bs=32, seed=0, tag=""):
    """val = (ids, groups) -> keeps the best epoch by the selection metric."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net(mu.shape[0], cfg["C"], cfg["dil"], cfg["k"], cfg["p"]).to(DEV)
    with torch.no_grad():  # start the speed head at the mean log speed
        net.out.bias[1] = float(np.mean(np.concatenate([np.log(np.maximum(clips[c]["v"], 5.0)) for c in tr_ids])))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-2)
    nb = math.ceil(len(tr_ids) / bs); total = epochs * nb
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=total, pct_start=min(0.3, max(0.1, 3.0 / total)))
    best = (np.inf, None, -1, None); t0 = time.time()
    for ep in range(1, epochs + 1):
        net.train(); perm = rng.permutation(len(tr_ids)); tl = 0.0
        # bucket by length (sort within chunks of 8 batches) to limit padding
        chunks = [perm[i:i + 8 * bs] for i in range(0, len(perm), 8 * bs)]
        batches = []
        for ch in chunks:
            ch = sorted(ch, key=lambda i: len(clips[tr_ids[i]]["X"]))
            batches += [ch[i:i + bs] for i in range(0, len(ch), bs)]
        rng.shuffle(batches)
        for b in batches:
            fl = (rng.random(len(b)) < 0.5) if cfg.get("mirror") else None
            x, m, y, lv = [u.to(DEV) for u in make_batch(clips, [tr_ids[i] for i in b], mu, sd, flip=fl)]
            o = net(x, m); mm = m[:, 0]; n = mm.sum()
            yp, lvp = o[:, 0], o[:, 1]
            l_step = (F.smooth_l1_loss(yp, y, beta=0.5, reduction="none") * mm).sum() / n
            hp = torch.cumsum(yp * mm, 1); hy = torch.cumsum(y * mm, 1)
            l_head = ((((hp - hy) / 10.0) ** 2).clamp(max=25.0) * mm).sum() / n
            l_v = ((lvp - lv).abs() * mm).sum() / n
            # clip-distance error (relative)
            dt = 0.04
            dp = (torch.exp(lvp) * mm).sum(1) * dt; dy = (torch.exp(lv) * mm).sum(1) * dt
            l_d = (torch.log(dp.clamp(min=1)) - torch.log(dy.clamp(min=1))).abs().mean()
            loss = l_step + cfg["wh"] * l_head + cfg["wv"] * (l_v + l_d)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step(); tl += loss.item()
        msg = f"[seq{tag}] epoch {ep}/{epochs}  loss {tl/len(batches):.4f}  elapsed {(time.time()-t0)/60:.1f} min"
        if val is not None and (ep % 2 == 0 or ep == epochs):
            vids, groups = val
            ev = evaluate(predict(net, clips, vids, mu, sd), clips, groups)
            sel = 0.5 * (ev.loc["all", "head_rms_med"] + ev.loc["held-out circuits", "head_rms_med"]) \
                if "held-out circuits" in ev.index else ev.loc["all", "head_rms_med"]
            msg += (f"  | val heading rms med all {ev.loc['all','head_rms_med']:.2f}"
                    + (f"  held-out {ev.loc['held-out circuits','head_rms_med']:.2f}" if "held-out circuits" in ev.index else "")
                    + f"  dist err {100*ev.loc['all','dist_rel_med']:.1f}%")
            if sel < best[0]:
                best = (sel, copy.deepcopy(net.state_dict()), ep, ev)
        print(msg, flush=True)
    if val is not None:
        net.load_state_dict(best[1])
        return net, best[2], best[3], best[0]
    return net, epochs, None, None


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--feat_train_dir", required=True)
    ap.add_argument("--feat_test_dir", default=None)
    ap.add_argument("--val_ids", required=True)
    ap.add_argument("--holdout_tracks", default="")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--configs", default="base,wide,nohead",
                    help="comma list from: base, wide, nohead, deep")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--write_holdout_all", action="store_true",
                    help="also write files for all training clips of --holdout_tracks (eval model)")
    ap.add_argument("--no_test", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mirror", action="store_true", help="left-right mirror augmentation (p=0.5 per clip)")
    ap.add_argument("--audio_dir", default=None, help="train-clip audio features (audio_feats.py)")
    ap.add_argument("--audio_test_dir", default=None, help="test-clip audio features")
    ap.add_argument("--team_csv", default=None, help="clip_id,cluster (team_clusters.py): one-hot appended to the features")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out_dir, exist_ok=True)
    holdout = set(nfc(t) for t in a.holdout_tracks.split(",") if t)
    CFG = {
        "base":   dict(C=128, dil=[1, 2, 4, 8, 16, 1], k=5, p=0.1, lr=2e-3, wh=1.0, wv=3.0),
        "wide":   dict(C=192, dil=[1, 2, 4, 8, 16, 1], k=5, p=0.2, lr=1.5e-3, wh=1.0, wv=3.0),
        "nohead": dict(C=128, dil=[1, 2, 4, 8, 16, 1], k=5, p=0.1, lr=2e-3, wh=0.0, wv=3.0),
        "deep":   dict(C=128, dil=[1, 2, 4, 8, 16, 32, 1, 2], k=5, p=0.1, lr=1.5e-3, wh=1.0, wv=3.0),
    }

    for _c in CFG.values():
        _c["mirror"] = a.mirror
    train_df = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8")
    train_df["track"] = train_df.track.map(nfc)
    c2t = dict(zip(train_df.clip_id, train_df.track))
    val_ids = set(l.strip() for l in open(a.val_ids) if l.strip())
    avail = [os.path.basename(f)[:-4] for f in glob.glob(os.path.join(a.feat_train_dir, "*.npz"))]
    avail = sorted(c for c in avail if c in c2t)
    if a.limit:
        avail = avail[:a.limit]
    t0 = time.time()
    global DEV
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[seq] device {DEV}", flush=True)
    clips = load_feats(a.feat_train_dir, avail, 0)
    if a.audio_dir:
        add_audio(clips, a.audio_dir)
    global TEAM
    if a.team_csv:
        _t = pd.read_csv(a.team_csv); TEAM = dict(zip(_t.clip_id, _t.cluster))
        add_team(clips)
    print(f"[seq] loaded {len(clips)} train-clip feature files in {time.time()-t0:.0f}s", flush=True)
    tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "heading_deg", "speed_mps"])
    tel = tel[tel.clip_id.isin(set(clips))].sort_values(["clip_id", "t_s"])
    for cid, tc in tel.groupby("clip_id"):
        r = clips[cid]; ts = tc.t_s.to_numpy()
        h = np.interp(r["t"], ts, tc.heading_deg.to_numpy())
        mid = 0.5 * (r["t"][1:] + r["t"][:-1])
        r["y"] = np.diff(h)[: len(r["X"])].astype(np.float32)
        r["v"] = np.interp(mid, ts, tc.speed_mps.to_numpy())[: len(r["X"])].astype(np.float32)
        r["dt"] = np.diff(r["t"])[: len(r["X"])]
    clips = {c: r for c, r in clips.items() if "y" in r and len(r["y"]) == len(r["X"])}
    tr_ids = [c for c in clips if c not in val_ids and c2t[c] not in holdout]
    va_ids = [c for c in clips if c in val_ids]
    groups = {"all": va_ids, "seen": [c for c in va_ids if c2t[c] not in holdout],
              "held-out circuits": [c for c in va_ids if c2t[c] in holdout]}
    Xs = np.concatenate([clips[c]["X"] for c in tr_ids])
    mu = Xs.mean(0); sd = Xs.std(0) + 1e-6
    print(f"[seq] train clips {len(tr_ids)} ({len(Xs):,} steps, {Xs.shape[1]} features), val clips {len(va_ids)} "
          f"({len(groups['held-out circuits'])} on held-out circuits); threads {a.threads}", flush=True)
    del Xs

    # ---- config grid with the eval protocol ----
    results = {}
    for name in [c for c in a.configs.split(",") if c]:
        print(f"\n===== config {name}: {CFG[name]} =====", flush=True)
        net, ep, ev, sel = train(CFG[name], clips, tr_ids, mu, sd, a.epochs, val=(va_ids, groups), seed=a.seed, tag=f":{name}")
        results[name] = dict(net=net, ep=ep, ev=ev, sel=sel)
        print(f"[seq:{name}] best epoch {ep}, selection metric {sel:.3f}", flush=True)
        print(ev.round(3).to_string(), flush=True)

    print("\n==== sequence model, validation clips (compare HGB ctx12: heading rms med all 7.54, "
          "seen 7.29, held-out 10.55) ====")
    tab = pd.concat({n: r["ev"] for n, r in results.items()}, names=["config", "group"])
    print(tab[["n", "corr", "gain", "head_rms_med", "head_rms_p90", "end_err_med", "speed_mae",
               "dist_err_med", "dist_rel_med"]].round(3).to_string())
    best = min(results, key=lambda n: results[n]["sel"])
    print(f"\n[seq] best config: {best} (epoch {results[best]['ep']})", flush=True)
    json.dump({"config": best, "epoch": results[best]["ep"], "cfg": CFG[best],
               "val": results[best]["ev"].reset_index().to_dict("records")},
              open(os.path.join(a.out_dir, "_seq_summary.json"), "w"), default=float)

    def write(cid, r, yaw, spd):
        np.savez_compressed(os.path.join(a.out_dir, cid + ".npz"), t=r["t"][: len(yaw) + 1], yaw=yaw,
                            ok=np.ones(len(yaw), bool), n_raw_frames=r["nraw"], native_fps=r["fps"], speed=spd)

    pv = predict(results[best]["net"], clips, va_ids, mu, sd)
    for c in va_ids:
        write(c, clips[c], *pv[c])
    print(f"[seq] wrote {len(va_ids)} validation-clip files -> {a.out_dir}", flush=True)
    if a.write_holdout_all and holdout:
        hids = [c for c in clips if c2t[c] in holdout and c not in val_ids]
        ph = predict(results[best]["net"], clips, hids, mu, sd)
        for c in hids:
            write(c, clips[c], *ph[c])
        print(f"[seq] wrote {len(hids)} extra held-out-circuit clip files (full-circuit simulation)", flush=True)

    # ---- refit on all training clips, then the test clips ----
    if a.feat_test_dir and not a.no_test:
        ep = max(results[best]["ep"], 10)
        print(f"\n[seq] refitting {best} on all {len(clips)} training clips for {ep} epochs ...", flush=True)
        net, _, _, _ = train(CFG[best], clips, list(clips), mu, sd, ep, val=None, seed=a.seed, tag=":refit")
        tids = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(a.feat_test_dir, "*.npz")))
        n = 0
        for k in range(0, len(tids), 1000):
            tf = load_feats(a.feat_test_dir, tids[k:k + 1000], 0)
            if a.audio_test_dir:
                add_audio(tf, a.audio_test_dir)
                add_team(tf)
            p = predict(net, tf, list(tf), mu, sd)
            for c, r in tf.items():
                write(c, r, *p[c]); n += 1
            print(f"[seq] test {min(k+1000, len(tids))}/{len(tids)}", flush=True)
        print(f"[seq] wrote {n} test-clip files -> {a.out_dir}")
    print("[seq] done")


if __name__ == "__main__":
    main()
