"""Is there usable engine sound in the clips? (10 random training clips + 3 test clips)

For every clip: audio stream info, then mono 16 kHz audio ->
  * spectrogram 50-2000 Hz with the telemetry speed overlaid (training clips)
  * tracked engine frequency f(t) (strongest harmonic ridge, continuity-constrained)
  * f / speed ratio over time: inside one gear it should be flat (rpm proportional to
    speed); gear shifts show up as steps, so the ratio clusters into ~8 levels
Writes ../feats/audio_probe/<clip>.png, <clip>.wav and summary.csv; prints a table.
Decoding uses the ffmpeg binary if present, else PyAV (pip install --target ../pylibs av).

  python audio_probe.py --data_dir ../data --n 10 --n_test 3
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import wave

import numpy as np
import pandas as pd

SR = 16000


def probe(path):
    if shutil.which("ffprobe"):
        r = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", path], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        st = json.loads(r.stdout or "{}").get("streams", [])
        a = [s for s in st if s.get("codec_type") == "audio"]
        if not a:
            return None
        s = a[0]
        return dict(codec=s.get("codec_name"), sr=int(s.get("sample_rate", 0)), ch=int(s.get("channels", 0)),
                    bitrate=s.get("bit_rate"))
    try:
        import av
        c = av.open(path)
        a = [s for s in c.streams if s.type == "audio"]
        if not a:
            return None
        s = a[0]
        return dict(codec=s.codec_context.name, sr=s.rate, ch=s.channels, bitrate=s.bit_rate)
    except ImportError:
        return {"codec": "unknown (no ffprobe / PyAV)"}


def load_audio(path):
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                           capture_output=True, stdin=subprocess.DEVNULL)
        return np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768.0
    import av
    c = av.open(path)
    res = av.AudioResampler(format="s16", layout="mono", rate=SR)
    out = []
    for fr in c.decode(audio=0):
        for f2 in res.resample(fr):
            out.append(f2.to_ndarray().ravel())
    return np.concatenate(out).astype(np.float32) / 32768.0


def track_freq(S, freqs, lo=80.0, hi=1500.0, jump_hz=60.0):
    """Viterbi-like ridge: strongest bin per frame with a penalty on jumps."""
    band = (freqs >= lo) & (freqs <= hi)
    P = np.log(S[band] + 1e-10); f = freqs[band]
    n = P.shape[1]
    idx = np.zeros(n, int); idx[0] = int(np.argmax(P[:, 0]))
    df = f[1] - f[0]
    for t in range(1, n):
        pen = ((np.arange(len(f)) - idx[t - 1]) * df / jump_hz) ** 2
        idx[t] = int(np.argmax(P[:, t] - pen))
    return f[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--n_test", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out_dir", default="../feats/audio_probe")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import stft
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    tr = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8")
    trp = sorted(glob.glob(f"{a.data_dir}/train/*.mp4"))
    tep = sorted(glob.glob(f"{a.data_dir}/validation/*.mp4"))
    pick = [(p, "train") for p in rng.choice(trp, a.n, replace=False)] + \
           [(p, "test") for p in rng.choice(tep, a.n_test, replace=False)]
    ids = [os.path.basename(p)[:-4] for p, _ in pick]
    tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "speed_mps"])
    tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
    rows = []
    for p, split in pick:
        cid = os.path.basename(p)[:-4]
        info = probe(p)
        row = dict(clip=cid, split=split, track=tr.set_index("clip_id").track.get(cid, "?"), audio=info is not None)
        if info is None:
            rows.append(row); print(f"[audio] {cid} ({split}): NO audio stream", flush=True); continue
        row.update({f"a_{k}": v for k, v in info.items()})
        x = load_audio(p)
        row["dur_s"] = len(x) / SR; row["rms_db"] = float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9))
        with wave.open(os.path.join(a.out_dir, cid + ".wav"), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
        f, t, Z = stft(x, fs=SR, nperseg=4096, noverlap=4096 - 800)
        S = np.abs(Z) ** 2
        fe = track_freq(S, f)
        fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
        m = (f >= 40) & (f <= 2000)
        ax[0].pcolormesh(t, f[m], 10 * np.log10(S[m] + 1e-12), shading="auto", cmap="magma")
        ax[0].plot(t, fe, "c-", lw=1, label="tracked engine frequency")
        ax[0].set_ylabel("Hz"); ax[0].set_title(f"{cid}  {row['track']}  ({split})"); ax[0].legend(loc="upper right")
        if cid in tel.groups:
            g = tel.get_group(cid)
            v = np.interp(t, g.t_s.to_numpy(), g.speed_mps.to_numpy())
            ax2 = ax[1]; ax2.plot(t, v * 3.6, "k-", label="telemetry speed (km/h)")
            ax3 = ax2.twinx(); ax3.plot(t, fe, "c-", alpha=0.8, label="engine freq (Hz)"); ax3.set_ylabel("Hz")
            ratio = fe / np.maximum(v, 5)
            ax2.set_ylabel("km/h"); ax2.legend(loc="upper left"); ax3.legend(loc="upper right")
            from scipy.stats import spearmanr
            row["corr_f_speed"] = float(spearmanr(fe, v).correlation)
            row["speed_kmh_range"] = f"{3.6 * v.min():.0f}-{3.6 * v.max():.0f}"
            # share of time the f/v ratio is within 5% of its local (1 s) median -> in-gear steadiness
            k = max(int(1.0 / (t[1] - t[0])), 3)
            med = pd.Series(ratio).rolling(k, center=True, min_periods=1).median().to_numpy()
            row["ratio_steady_frac"] = float(np.mean(np.abs(ratio / med - 1) < 0.05))
        else:
            ax[1].plot(t, fe, "c-"); ax[1].set_ylabel("engine freq (Hz)")
        row["f_med_hz"] = float(np.median(fe)); row["f_range_hz"] = f"{np.percentile(fe, 5):.0f}-{np.percentile(fe, 95):.0f}"
        ax[1].set_xlabel("s")
        fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, cid + ".png"), dpi=80); plt.close(fig)
        rows.append(row)
        print(f"[audio] {cid} ({split}): {info}  {row.get('corr_f_speed', '')}", flush=True)
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(a.out_dir, "summary.csv"), index=False)
    pd.set_option("display.width", 220)
    print("\n==== audio probe ====")
    print(s.round(3).to_string(index=False))
    print(f"\n[audio] figures + wav in {a.out_dir}")


if __name__ == "__main__":
    main()
