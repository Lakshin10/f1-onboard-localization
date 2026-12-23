"""Audio at scale: does the engine note give the clip's speed SHAPE (and gear lines)?

On the validation clips (rows of a retrieval eval csv, so start/end are our real
predictions), per clip:
  1. engine pitch track f(t) (10 ms): harmonic-salience comb over 70-1000 Hz
     (10 harmonics, sub-octave penalty) + Viterbi (smooth moves, penalised jumps)
  2. audio relative speed: speed is continuous, so log v(t) = cumulative d log f with
     the jumps (gear shifts, harmonic switches, blips) removed -> v_rel up to a scale
  3. path points placed by cumulative distance  s(t_k) = s0 + span * C(t_k)/C(T)  with
       profile : as predicted (circuit average speed profile)   [current]
       flow    : learned optical-flow speed (yaw_ens files)
       audio   : the audio relative speed above
       truth   : telemetry speed (ORACLE: the best any speed shape can do)
     and scored with the Kaggle metric (s_path, score), plus the RMS shape error (m)
  4. gear lines: histogram of log(f / v_telemetry) over all confident frames
     (discrete peaks = gears; saved as png), and the audio-telemetry lag.

  python audio_eval.py --pred ../feats/ret_joint_val.csv --yaw_dir ../feats/yaw_ens --n 1500
"""
import argparse
import os
import pickle
import subprocess

import multiprocessing as mp
import numpy as np
import pandas as pd

from f1common import PATH_FRACS, SUB_COLS, nfc, score_predictions, true_path_points

SR = 16000; HOP = 160; NFFT = 8192
F0 = np.exp(np.linspace(np.log(70), np.log(1000), 534))   # 0.5% steps


def load_audio(path):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                       capture_output=True, stdin=subprocess.DEVNULL)
    return np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768.0


def pitch_track(x, jump_cost=6.0, step_cost=0.6):
    win = np.hanning(2048).astype(np.float32)
    n = 1 + max(0, (len(x) - 2048) // HOP)
    fr = np.lib.stride_tricks.as_strided(x, (n, 2048), (x.strides[0] * HOP, x.strides[0])) * win
    mag = np.log(np.abs(np.fft.rfft(fr, NFFT, axis=1)) + 1e-6)          # (n, NFFT/2+1)
    mag -= np.median(mag, axis=1, keepdims=True)
    fb = np.fft.rfftfreq(NFFT, 1 / SR)
    K = np.arange(1, 11); w = 0.85 ** K
    def at(freqs):  # (F, K) -> bin interp
        idx = freqs / fb[1]
        return idx
    on = at(F0[:, None] * K[None, :]); off = at(F0[:, None] * (K[None, :] - 0.5))
    on = np.clip(on, 0, len(fb) - 2); off = np.clip(off, 0, len(fb) - 2)
    i0 = on.astype(int); a = on - i0; j0 = off.astype(int); b = off - j0
    S = ((mag[:, i0] * (1 - a) + mag[:, i0 + 1] * a) * w).sum(-1) - 0.7 * ((mag[:, j0] * (1 - b) + mag[:, j0 + 1] * b) * w).sum(-1)
    S = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-6)
    # Viterbi: neighbour moves (+-3 bins) cost step_cost per bin, anything else costs jump_cost
    F = len(F0); D = S[0].copy(); back = np.zeros((n, F), np.int32)
    for t in range(1, n):
        best = np.full(F, -np.inf); arg = np.zeros(F, np.int32)
        for d in range(-3, 4):
            sh = np.roll(D, d) - step_cost * abs(d)
            if d > 0:
                sh[:d] = -np.inf
            elif d < 0:
                sh[d:] = -np.inf
            m = sh > best; best[m] = sh[m]; arg[m] = (np.arange(F) - d)[m]
        g = int(np.argmax(D)); gj = D[g] - jump_cost
        m = gj > best; best[m] = gj; arg[m] = g
        D = best + S[t]; back[t] = arg
    path = np.zeros(n, int); path[-1] = int(np.argmax(D))
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    conf = S[np.arange(n), path]
    tt = (np.arange(n) * HOP + 1024) / SR
    return tt, F0[path], conf


def rel_speed(f, jump=0.03):
    d = np.diff(np.log(f))
    d[np.abs(d) > jump] = 0.0
    return np.exp(np.concatenate([[0.0], np.cumsum(d)]))


def place(row, g, L, tt, v, dur):
    s0 = row.fraction_start * L; se = max(row.fraction_end * L, s0)
    C = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(tt))])
    tq = PATH_FRACS * dur
    Cq = np.interp(tq, tt, C); Ce = np.interp(dur, tt, C)
    sp = s0 + (se - s0) * Cq / max(Ce, 1e-6)
    px, py = g.xy_at(np.minimum(sp, L))
    out = row.copy()
    for i in range(6):
        out[f"x{i+1}"] = float(px[i]); out[f"y{i+1}"] = float(py[i])
    return out


G = {}


def work(cid):
    a = G["args"]
    try:
        x = load_audio(os.path.join(a.data_dir, "train", cid + ".mp4"))
        if len(x) < SR:
            return cid, None
        tt, f, conf = pitch_track(x)
        return cid, (tt, f, conf)
    except Exception as e:  # noqa
        return cid, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--priors", default="../feats/priors_full.pkl")
    ap.add_argument("--pred", default="../feats/ret_joint_val.csv")
    ap.add_argument("--yaw_dir", default="../feats/yaw_ens")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--out_dir", default="../feats/audio_eval")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    G["args"] = a
    pri = pickle.load(open(a.priors, "rb"))
    geo = {t: r["geom"] for t, r in pri["tracks"].items()}
    tr = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc)
    tr = tr.set_index("clip_id")
    pred = pd.read_csv(a.pred, encoding="utf-8"); pred["track"] = pred.track.map(nfc)
    pred = pred[pred.clip_id.isin(tr.index) & (pred.track == tr.track.reindex(pred.clip_id).values)]
    pred = pred.sample(min(a.n, len(pred)), random_state=0).set_index("clip_id")
    ids = pred.index.tolist()
    print(f"[aud] {len(ids)} validation clips with the right circuit; tracking pitch on {a.workers} workers ...", flush=True)
    with mp.get_context("fork").Pool(a.workers) as pool:
        res = {}
        for k, (cid, r) in enumerate(pool.imap_unordered(work, ids, chunksize=4)):
            res[cid] = r
            if (k + 1) % 200 == 0:
                print(f"[aud] {k+1}/{len(ids)}", flush=True)
    tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m", "speed_mps"])
    tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
    variants = {k: [] for k in ("profile", "flow", "audio", "truth")}
    ratios, lags, shape = [], [], []
    for cid in ids:
        r = pred.loc[cid].copy(); r["clip_id"] = cid
        g = geo[r.track]; L = g.L; dur = float(tr.loc[cid, "duration_s"]); tc = tel.get_group(cid)
        variants["profile"].append(r)
        variants["truth"].append(place(r, g, L, tc.t_s.to_numpy(), tc.speed_mps.to_numpy(), dur))
        fz = os.path.join(a.yaw_dir, cid + ".npz")
        if os.path.exists(fz):
            z = np.load(fz); t = z["t"][: len(z["speed"]) + 1].astype(float)
            variants["flow"].append(place(r, g, L, 0.5 * (t[1:] + t[:-1]) - t[0], z["speed"].astype(float), dur))
        else:
            variants["flow"].append(r)
        ar = res.get(cid)
        if ar is None:
            variants["audio"].append(r); continue
        tt, f, conf = ar
        vr = rel_speed(f)
        variants["audio"].append(place(r, g, L, tt, vr, dur))
        vt = np.interp(tt, tc.t_s.to_numpy(), tc.speed_mps.to_numpy())
        ok = (conf > np.percentile(conf, 30)) & (vt > 20)
        ratios.append(np.log(f[ok] / vt[ok]))
        # lag between audio-derived and telemetry speed changes
        dv = np.diff(np.log(np.maximum(vt, 5))); da = np.diff(np.log(vr))
        if len(dv) > 200 and dv.std() > 0 and da.std() > 0:
            best = max(range(-50, 51), key=lambda l: np.corrcoef(np.roll(da, l)[60:-60], dv[60:-60])[0, 1])
            lags.append(best * HOP / SR)
        # shape: normalised cumulative distance error at the six fractions (scale removed), in metres
        Ct = np.interp(PATH_FRACS * dur, tc.t_s.to_numpy(), np.concatenate([[0], np.cumsum(tc.speed_mps.to_numpy()[1:] * np.diff(tc.t_s.to_numpy()))]))
        Ca = np.interp(PATH_FRACS * dur, tt, np.concatenate([[0], np.cumsum(vr[1:] * np.diff(tt))]))
        span_t = Ct[-1] if Ct[-1] > 0 else 1
        shape.append(dict(clip_id=cid, audio_shape_rms_m=float(np.sqrt(np.mean((Ca / max(Ca[-1], 1e-6) - Ct / span_t) ** 2)) * span_t),
                          corr_dlog=float(np.corrcoef(da, dv)[0, 1]) if len(dv) > 10 and da.std() > 0 else np.nan))
    truth = tr.loc[ids]
    lengths = {t: g.L for t, g in geo.items()}
    tps = {c: true_path_points(tel.get_group(c), truth.loc[c, "duration_s"]) for c in ids}
    rows = []
    for k, v in variants.items():
        p = pd.DataFrame(v).set_index("clip_id")[SUB_COLS[1:]]
        sc = score_predictions(p, truth, lengths, tps)
        rows.append(dict(path_from=k, s_path=sc.s_path.mean(), path_err_med=sc.e_path.median(), score=sc.score.mean()))
    pd.set_option("display.width", 200)
    print("\n==== path points placed by cumulative distance of different speed traces (same start/end) ====")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    sh = pd.DataFrame(shape)
    print(f"\n[aud] audio shape error (scale removed): median {sh.audio_shape_rms_m.median():.1f} m, p90 {sh.audio_shape_rms_m.quantile(.9):.1f} m; "
          f"corr(d log v_audio, d log v_tel) median {sh.corr_dlog.median():.2f}")
    if lags:
        print(f"[aud] audio vs telemetry lag: median {np.median(lags):+.2f} s (IQR {np.percentile(lags, 25):+.2f} .. {np.percentile(lags, 75):+.2f})")
    R = np.concatenate(ratios)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.hist(R, bins=400, color="k"); ax.set_xlabel("log(f_audio / v_telemetry)"); ax.set_title("gear lines? (all confident frames)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "ratio_hist.png"), dpi=90)
    h, e = np.histogram(R, bins=400)
    top = np.argsort(h)[-12:][::-1]
    print("[aud] histogram peaks at log-ratio: " + ", ".join(f"{0.5*(e[i]+e[i+1]):.3f}" for i in sorted(top)))
    sh.to_csv(os.path.join(a.out_dir, "shape.csv"), index=False)
    print(f"[aud] wrote {a.out_dir}/ratio_hist.png and shape.csv")


if __name__ == "__main__":
    main()
