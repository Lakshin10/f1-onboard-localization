"""Per-step audio features for the speed model (one npz per clip, 40 ms steps like the flow features).

Per 40 ms step (128 ms window, zero-padded FFT, 16 kHz mono):
  * harmonic salience on 320 log-spaced pitch candidates 60-1000 Hz (0.88% apart; sum of
    10 harmonics minus the half-harmonics, z-scored per step): the engine pitch shows up as a
    sharp ridge, gear shifts as jumps, and its exact position (to <1%) is what carries speed
  * 64 log-spaced band energies 60-6000 Hz minus the clip median (engine timbre, which also
    differs between power-unit makers -> helps the model pick the right gear ladder)
Output: <out_dir>/<clip>.npz with t (step centres, s from clip start) and A (steps x 384, float16).

  python audio_feats.py --data_dir ../data --split train --shard 0 --nshards 8 --out_dir ../feats/audiofeat/train
"""
import argparse
import glob
import os
import subprocess
import time

import multiprocessing as mp
import numpy as np

SR = 16000; HOP = 640; WIN = 2048; NFFT = 8192
F0 = np.exp(np.linspace(np.log(60), np.log(1000), 320))
fb = np.fft.rfftfreq(NFFT, 1 / SR)
K = np.arange(1, 11); W = 0.85 ** K
ON = np.clip(F0[:, None] * K[None, :] / fb[1], 0, len(fb) - 2)
OFF = np.clip(F0[:, None] * (K[None, :] - 0.5) / fb[1], 0, len(fb) - 2)
I0, A0 = ON.astype(int), ON - ON.astype(int)
J0, B0 = OFF.astype(int), OFF - OFF.astype(int)
BANDS = np.exp(np.linspace(np.log(60), np.log(6000), 65))
BIDX = [(np.searchsorted(fb, BANDS[i]), max(np.searchsorted(fb, BANDS[i + 1]), np.searchsorted(fb, BANDS[i]) + 1)) for i in range(64)]


def load_audio(path):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                       capture_output=True, stdin=subprocess.DEVNULL)
    return np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768.0


def features(x):
    x = np.concatenate([np.zeros(WIN // 2, np.float32), x, np.zeros(WIN // 2, np.float32)])
    n = 1 + max(0, (len(x) - WIN) // HOP)
    fr = np.lib.stride_tricks.as_strided(x, (n, WIN), (x.strides[0] * HOP, x.strides[0])) * np.hanning(WIN).astype(np.float32)
    P = np.abs(np.fft.rfft(fr, NFFT, axis=1)) ** 2
    L = np.log(P + 1e-9)
    Lm = L - np.median(L, axis=1, keepdims=True)
    S = ((Lm[:, I0] * (1 - A0) + Lm[:, I0 + 1] * A0) * W).sum(-1) - 0.7 * ((Lm[:, J0] * (1 - B0) + Lm[:, J0 + 1] * B0) * W).sum(-1)
    S = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-6)
    E = np.stack([np.log(P[:, a:b].mean(1) + 1e-9) for a, b in BIDX], 1)
    E = E - np.median(E, axis=0, keepdims=True)
    t = np.arange(n) * HOP / SR
    return t.astype(np.float32), np.concatenate([S, E], 1).astype(np.float16)


G = {}


def work(p):
    cid = os.path.basename(p)[:-4]
    out = os.path.join(G["out"], cid + ".npz")
    if os.path.exists(out):
        return 1
    try:
        x = load_audio(p)
        if len(x) < SR // 2:
            return 0
        t, A = features(x)
        np.savez(out, t=t, A=A)
        return 1
    except Exception:  # noqa
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--split", default="train")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--workers", type=int, default=22)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True); G["out"] = a.out_dir
    paths = sorted(glob.glob(os.path.join(a.data_dir, a.split, "*.mp4")))[a.shard::a.nshards]
    print(f"[af] {len(paths)} clips ({a.split}, shard {a.shard}/{a.nshards})", flush=True)
    t0 = time.time(); ok = 0
    with mp.get_context("fork").Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(work, paths, chunksize=8)):
            ok += r
            if (k + 1) % 500 == 0 or k + 1 == len(paths):
                el = time.time() - t0
                print(f"[af] {k+1}/{len(paths)}  ok {ok}  {el/60:.1f} min  ETA {el/(k+1)*(len(paths)-k-1)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
