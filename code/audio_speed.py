"""Absolute speed from audio by snapping engine pitch to gear lines (Tier 2), on test-like clips.

pitch/speed (f / v) only takes a few discrete values (one per gear, x harmonic the tracker
locked on). Lines are learned from TRAINING clips (histogram peaks of log(f/v_telemetry)).
For an evaluation clip, the pitch track is cut at jumps (shifts / harmonic switches) and each
segment is assigned the line closest to log(f / v_flow) (flow = learned optical-flow speed,
the noisy prior); v_audio = f / line. Distance over the clip is compared with telemetry for
flow alone, audio alone, and fused (median of segment-wise ratios).

Evaluation clips: the GROUPED split (other sessions) with the grouped-split sequence model's
speed (yaw_seq_g1) -> the test-like setting where flow speed is 4-5% off.
"""
import argparse
import glob
import os

import multiprocessing as mp
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from audio_eval import load_audio, pitch_track
from f1common import nfc

G = {}


def track(cid):
    f = os.path.join(G["cache"], cid + ".npz")
    if os.path.exists(f):
        z = np.load(f); return cid, (z["tt"], z["f"], z["conf"])
    try:
        x = load_audio(os.path.join(G["data_dir"], "train", cid + ".mp4"))
        if len(x) < 16000:
            return cid, None
        tt, fr, conf = pitch_track(x)
        np.savez(f, tt=tt, f=fr, conf=conf)
        return cid, (tt, fr, conf)
    except Exception:  # noqa
        return cid, None


def segments(f, jump=0.03):
    d = np.abs(np.diff(np.log(f)))
    cut = np.where(d > jump)[0] + 1
    return np.split(np.arange(len(f)), cut)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--flow_dir", default="../feats/yaw_seq_g1")
    ap.add_argument("--eval_ids", default="../data/val_grp_ids.txt")
    ap.add_argument("--n_train", type=int, default=1500)
    ap.add_argument("--n_eval", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--cache", default="../feats/audio_tracks")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True); G.update(cache=a.cache, data_dir=a.data_dir)
    tr = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc)
    H = {"2025_hungarian", "2025_canadian", "2025_austrian"}
    ev = [l.strip() for l in open(a.eval_ids) if l.strip()]
    ev = [c for c in ev if os.path.exists(os.path.join(a.flow_dir, c + ".npz"))]
    rng = np.random.default_rng(0)
    ev = list(rng.choice(ev, min(a.n_eval, len(ev)), replace=False))
    pool_ids = sorted(set(tr.clip_id) - set(ev) - set(l.strip() for l in open(a.eval_ids)))
    trn = list(rng.choice(pool_ids, min(a.n_train, len(pool_ids)), replace=False))
    ids = trn + ev
    print(f"[as] pitch tracks: {len(trn)} line-learning clips + {len(ev)} evaluation clips", flush=True)
    res = {}
    with mp.get_context("fork").Pool(a.workers) as pool:
        for k, (cid, r) in enumerate(pool.imap_unordered(track, ids, chunksize=4)):
            res[cid] = r
            if (k + 1) % 500 == 0:
                print(f"[as] {k+1}/{len(ids)}", flush=True)
    tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "speed_mps"])
    tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
    # ---- gear lines from training clips ----
    R = []
    for c in trn:
        r = res.get(c)
        if r is None or c not in tel.groups:
            continue
        tt, f, conf = r; g = tel.get_group(c)
        v = np.interp(tt, g.t_s.to_numpy(), g.speed_mps.to_numpy())
        ok = (conf > np.percentile(conf, 30)) & (v > 20)
        R.append(np.log(f[ok] / v[ok]))
    R = np.concatenate(R)
    h, e = np.histogram(R, bins=600, range=(np.percentile(R, 0.5), np.percentile(R, 99.5)))
    hs = np.convolve(h, np.ones(3) / 3, mode="same")
    pk, prop = find_peaks(hs, distance=int(0.06 / (e[1] - e[0])), prominence=hs.max() * 0.05)
    lines = 0.5 * (e[pk] + e[pk + 1])
    print(f"[as] {len(lines)} gear lines (log f/v): " + ", ".join(f"{l:.3f}" for l in lines), flush=True)
    print("[as] steps between neighbouring lines: " + ", ".join(f"{100*(np.exp(d)-1):.0f}%" for d in np.diff(lines)))
    # ---- evaluation ----
    rows = []
    for c in ev:
        r = res.get(c)
        if r is None or c not in tel.groups:
            continue
        tt, f, conf = r; g = tel.get_group(c)
        z = np.load(os.path.join(a.flow_dir, c + ".npz")); t = z["t"][: len(z["speed"]) + 1].astype(float)
        vfl = np.interp(tt, 0.5 * (t[1:] + t[:-1]) - t[0], z["speed"].astype(float))
        vt = np.interp(tt, g.t_s.to_numpy(), g.speed_mps.to_numpy())
        dt = np.diff(np.concatenate([[0], tt]))
        va = np.full(len(f), np.nan)
        for s in segments(f):
            if len(s) < 5:
                continue
            ratio = np.median(np.log(f[s] / np.maximum(vfl[s], 5)))
            li = lines[np.argmin(np.abs(lines - ratio))]
            if abs(li - ratio) < 0.08:
                va[s] = f[s] / np.exp(li)
        cover = np.isfinite(va).mean()
        vfu = np.where(np.isfinite(va), va, vfl)
        # clip-level scale: audio says how much flow is off where both exist
        okb = np.isfinite(va) & (conf > np.percentile(conf, 30))
        scale = np.exp(np.median(np.log(va[okb] / np.maximum(vfl[okb], 5)))) if okb.sum() > 20 else 1.0
        vsc = vfl * scale
        Dt = (vt * dt).sum()
        d = lambda v: (v * dt).sum() / Dt - 1
        rows.append(dict(clip=c, track=tr.set_index("clip_id").track[c], cover=cover,
                         flow=d(vfl), audio_fill=d(vfu), flow_rescaled=d(vsc)))
    df = pd.DataFrame(rows)
    print(f"\n==== distance error over the clip, {len(df)} grouped-split clips (test-like flow speed) ====")
    for col in ("flow", "audio_fill", "flow_rescaled"):
        x = df[col].abs()
        print(f"  {col:14s} median {100*x.median():.2f}%  mean {100*x.mean():.2f}%  within 2% {100*(x < .02).mean():.0f}%  "
              f"within 5% {100*(x < .05).mean():.0f}%  bias {100*df[col].median():+.2f}%")
    print(f"  audio coverage (frames snapped to a gear line): median {100*df.cover.median():.0f}%")
    print("\nper circuit (median |error| %, flow vs flow_rescaled):")
    print((df.groupby("track")[["flow", "flow_rescaled"]].agg(lambda x: 100 * x.abs().median())).round(2).to_string())
    df.to_csv("../feats/audio_speed_eval.csv", index=False)


if __name__ == "__main__":
    main()
