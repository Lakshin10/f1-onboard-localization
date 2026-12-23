"""Self-training of the per-step yaw model on UNSEEN-circuit clips with map pseudo labels.

The unseen clips are already placed on their circuit (bank alignment). Along a placed clip the map gives the heading
psi(s(t)), s(t) = s_start + kappa * learned_cumulative_distance(t), so every flow step gets a pseudo yaw target
diff(psi(s(t))). The sequence model (learn_seq.Net, flow + audio features, mirror augmentation) is trained on the
labelled training clips (telemetry yaw + speed) PLUS the placed unseen clips (pseudo yaw only; their speed loss is
masked so the learned speed is not fed back into itself).

  sim : unseen = Hungary/Canada/Austria training clips (their telemetry is NOT used for training), placed by the
        simulation rows; writes yaw files for ALL clips of those circuits and prints the TRUE heading error of
        the new model vs --cur_yaw (the current ensemble) on them.
  test: unseen = the unseen-routed test clips placed by the current submission rows; trained on all labelled
        training clips + the pseudo-labelled test clips; writes yaw files for --predict_ids.

Pseudo clips whose current integrated yaw disagrees with the map heading along their placement by more than
--rmse_max degrees (rms) are left out (probably misplaced).
"""
import argparse
import math
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import learn_seq as LS
from f1common import nfc
from heldout_bank import tables
from learn_yaw import heading_metrics, load_feats
from speed_span import speed_curve

CFG = dict(C=192, dil=[1, 2, 4, 8, 16, 1], k=5, p=0.2, lr=1.5e-3, wh=1.0, wv=3.0, mirror=True)


def pseudo_targets(clips, rows, trk, speed_dir, cur_yaw, rmse_max):
    """adds r['y'] (pseudo yaw per step) to the clips in rows; returns the kept ids and stats."""
    kept, rm = [], []
    for _, q in rows.iterrows():
        c = q.clip_id
        if c not in clips or q.track not in trk:
            continue
        sc = speed_curve(speed_dir, c)
        if sc is None:
            continue
        tt, cum, dur = sc
        T = trk[q.track]; L = T["L"]; D = float(np.interp(dur, tt, cum))
        k = (q.fraction_end - q.fraction_start) * L / D if D > 1 else 1.0
        if not (0.8 < k < 1.25):
            continue
        r = clips[c]; t = r["t"] - r["t"][0]
        s = (q.fraction_start * L + k * np.interp(t, tt, cum)) % L
        h = np.interp(s, T["s"], T["psi"])
        y = np.diff(h); y = (y + 180) % 360 - 180
        y = y[: len(r["X"])].astype(np.float32)
        if len(y) != len(r["X"]):
            continue
        f = os.path.join(cur_yaw, c + ".npz")
        if os.path.exists(f):
            z = np.load(f)["yaw"]; m = min(len(z), len(y))
            e = np.sqrt(np.mean((np.cumsum(z[:m]) - np.cumsum(y[:m])) ** 2)); rm.append(e)
            if e > rmse_max:
                continue
        r["y"] = y; r["v"] = np.full(len(y), 50.0, np.float32); r["dt"] = np.diff(r["t"])[: len(y)]; r["pseudo"] = True
        kept.append(c)
    return kept, np.array(rm)


def make_batch(clips, ids, mu, sd, flip=None):
    x, m, y, lv = LS.make_batch(clips, ids, mu, sd, flip=flip)
    wv = torch.tensor([0.0 if clips[c].get("pseudo") else 1.0 for c in ids])
    return x, m, y, lv, wv


def train(clips, tr_ids, mu, sd, epochs, seed, bs=32, tag=""):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); dev = LS.DEV
    net = LS.Net(mu.shape[0], CFG["C"], CFG["dil"], CFG["k"], CFG["p"]).to(dev)
    lab = [c for c in tr_ids if not clips[c].get("pseudo")]
    with torch.no_grad():
        net.out.bias[1] = float(np.mean(np.concatenate([np.log(np.maximum(clips[c]["v"], 5.0)) for c in lab])))
    opt = torch.optim.AdamW(net.parameters(), lr=CFG["lr"], weight_decay=1e-2)
    nb = math.ceil(len(tr_ids) / bs); total = epochs * nb
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=CFG["lr"], total_steps=total, pct_start=0.1)
    t0 = time.time()
    for ep in range(1, epochs + 1):
        net.train(); perm = rng.permutation(len(tr_ids)); tl = 0.0
        chunks = [perm[i:i + 8 * bs] for i in range(0, len(perm), 8 * bs)]
        batches = []
        for ch in chunks:
            ch = sorted(ch, key=lambda i: len(clips[tr_ids[i]]["X"]))
            batches += [ch[i:i + bs] for i in range(0, len(ch), bs)]
        rng.shuffle(batches)
        for b in batches:
            fl = rng.random(len(b)) < 0.5
            x, m, y, lv, wv = [u.to(dev) for u in make_batch(clips, [tr_ids[i] for i in b], mu, sd, flip=fl)]
            o = net(x, m); mm = m[:, 0]; n = mm.sum()
            yp, lvp = o[:, 0], o[:, 1]
            l_step = (F.smooth_l1_loss(yp, y, beta=0.5, reduction="none") * mm).sum() / n
            hp = torch.cumsum(yp * mm, 1); hy = torch.cumsum(y * mm, 1)
            l_head = ((((hp - hy) / 10.0) ** 2).clamp(max=25.0) * mm).sum() / n
            mv = mm * wv[:, None]; nv = mv.sum().clamp(min=1)
            l_v = ((lvp - lv).abs() * mv).sum() / nv
            dp = (torch.exp(lvp) * mm).sum(1) * 0.04; dy = (torch.exp(lv) * mm).sum(1) * 0.04
            l_d = ((torch.log(dp.clamp(min=1)) - torch.log(dy.clamp(min=1))).abs() * wv).sum() / wv.sum().clamp(min=1)
            loss = l_step + CFG["wh"] * l_head + CFG["wv"] * (l_v + l_d)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step(); tl += loss.item()
        if ep % 5 == 0 or ep == epochs or ep == 1:
            print(f"[st{tag}] epoch {ep}/{epochs}  loss {tl/len(batches):.4f}  {(time.time()-t0)/60:.1f} min  "
                  f"ETA {(time.time()-t0)/ep*(epochs-ep)/60:.1f} min", flush=True)
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sim", "test"], required=True)
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--priors", required=True)
    ap.add_argument("--flow_train", default="../feats/flowfeat/train")
    ap.add_argument("--flow_test", default="../feats/flowfeat/validation")
    ap.add_argument("--audio_train", default="../feats/audiofeat/train")
    ap.add_argument("--audio_test", default="../feats/audiofeat/validation")
    ap.add_argument("--pseudo_rows", required=True, help="placed unseen clips (clip_id, track, fraction_start, fraction_end)")
    ap.add_argument("--speed_dir", required=True, help="yaw dir whose speed gives the learned cumulative distance")
    ap.add_argument("--cur_yaw", required=True, help="current yaw dir (filter + comparison)")
    ap.add_argument("--holdout_tracks", default="", help="sim: circuits whose telemetry is NOT used")
    ap.add_argument("--predict_ids", default="", help="test: txt of clip ids to write")
    ap.add_argument("--rmse_max", type=float, default=15.0)
    ap.add_argument("--pseudo_rep", type=int, default=2, help="pseudo clips appear this many times per epoch")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--out_dir", required=True, help="writes <out_dir>_s<seed>/")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    LS.DEV = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    pri = pickle.load(open(a.priors, "rb")); trk = tables(pri)
    train_df = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); train_df["track"] = train_df.track.map(nfc)
    c2t = dict(zip(train_df.clip_id, train_df.track))
    hold = set(nfc(t) for t in a.holdout_tracks.split(",") if t)
    rows = pd.read_csv(a.pseudo_rows, encoding="utf-8"); rows["track"] = rows.track.map(nfc)
    if a.mode == "sim":
        rows = rows[rows.track.isin(hold)]
    import glob
    avail = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(a.flow_train, "*.npz")))
    avail = [c for c in avail if c in c2t]
    clips = load_feats(a.flow_train, avail, 0)
    LS.add_audio(clips, a.audio_train)
    # labelled targets (telemetry) for the non-holdout circuits
    tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "heading_deg", "speed_mps"])
    tel = tel[tel.clip_id.isin(set(clips))].sort_values(["clip_id", "t_s"])
    truth = {}
    for cid, tc in tel.groupby("clip_id"):
        r = clips[cid]; ts = tc.t_s.to_numpy()
        h = np.interp(r["t"], ts, tc.heading_deg.to_numpy()); mid = 0.5 * (r["t"][1:] + r["t"][:-1])
        y = np.diff(h)[: len(r["X"])].astype(np.float32)
        if c2t[cid] in hold:
            truth[cid] = y                                    # sim: only for the evaluation
            continue
        r["y"] = y; r["v"] = np.interp(mid, ts, tc.speed_mps.to_numpy())[: len(r["X"])].astype(np.float32)
        r["dt"] = np.diff(r["t"])[: len(r["X"])]
    lab_ids = [c for c, r in clips.items() if "y" in r and len(r["y"]) == len(r["X"])]
    if a.mode == "test":
        tids = set(rows.clip_id) | (set(l.strip() for l in open(a.predict_ids) if l.strip()) if a.predict_ids else set())
        tf = load_feats(a.flow_test, sorted(tids), 0); LS.add_audio(tf, a.audio_test)
        clips.update(tf)
        pred_ids = sorted(tids & set(tf))
    else:
        pred_ids = sorted(c for c in clips if c2t.get(c) in hold)
    ps_ids, rm = pseudo_targets(clips, rows, trk, a.speed_dir, a.cur_yaw, a.rmse_max)
    print(f"[st] {a.mode}: {len(lab_ids)} labelled clips, {len(ps_ids)} pseudo-labelled unseen clips "
          f"(rms of current yaw vs pseudo heading: median {np.median(rm):.1f} deg, > {a.rmse_max:g}: {(rm > a.rmse_max).mean()*100:.1f}%), "
          f"predict {len(pred_ids)}  ({(time.time()-t0)/60:.1f} min)", flush=True)
    if a.mode == "sim":   # how good are the pseudo labels themselves (vs telemetry)?
        e = [np.sqrt(np.mean((np.cumsum(clips[c]["y"]) - np.cumsum(truth[c][: len(clips[c]['y'])])) ** 2)) for c in ps_ids if c in truth]
        print(f"[st] pseudo-label heading rms vs TRUE: median {np.median(e):.2f} deg, p90 {np.percentile(e, 90):.2f}", flush=True)
    if a.mode == "sim":
        ids = [c for c in pred_ids if c in truth and os.path.exists(os.path.join(a.cur_yaw, c + ".npz"))]
        cy = {c: np.load(os.path.join(a.cur_yaw, c + ".npz"))["yaw"] for c in ids}
        ids = [c for c in ids if len(cy[c]) == len(truth[c])]
        hm = heading_metrics([cy[c] for c in ids], [truth[c] for c in ids])
        print(f"[st] CURRENT yaw ({a.cur_yaw}) TRUE heading on {len(ids)} unseen clips: rms med {hm['head_rms_med']:.2f} "
              f"p90 {hm['head_rms_p90']:.2f} corr {hm['corr']:.3f}", flush=True)
    tr_ids = lab_ids + ps_ids * a.pseudo_rep
    Xs = np.concatenate([clips[c]["X"] for c in lab_ids[::3]]); mu = Xs.mean(0); sd = Xs.std(0) + 1e-6; del Xs

    def write(d, cid, r, yaw, spd):
        np.savez_compressed(os.path.join(d, cid + ".npz"), t=r["t"][: len(yaw) + 1], yaw=yaw, ok=np.ones(len(yaw), bool),
                            n_raw_frames=r["nraw"], native_fps=r["fps"], speed=spd)

    for sd_ in [int(s) for s in a.seeds.split(",")]:
        d = f"{a.out_dir}_s{sd_}"; os.makedirs(d, exist_ok=True)
        net = train(clips, tr_ids, mu, sd, a.epochs, sd_, tag=f":s{sd_}")
        P = LS.predict(net, clips, pred_ids, mu, sd)
        for c in pred_ids:
            write(d, c, clips[c], *P[c])
        msg = f"[st:s{sd_}] wrote {len(pred_ids)} clips -> {d}"
        if a.mode == "sim":
            ids = [c for c in pred_ids if c in truth and len(truth[c]) == len(P[c][0])]
            hm = heading_metrics([P[c][0] for c in ids], [truth[c] for c in ids])
            msg += f"; TRUE heading on {len(ids)} unseen clips: rms med {hm['head_rms_med']:.2f} p90 {hm['head_rms_p90']:.2f} corr {hm['corr']:.3f}"
        print(msg, flush=True)
    print(f"[st] done ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
