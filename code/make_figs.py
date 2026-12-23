"""Report figures (CPU, ~10 min). Writes PNGs to ../report_figs/.

  fig_frames.png     onboard frames from 8 circuits with the image regions we use (scenery band, car/helmet crop)
  fig_data.png       clips per circuit (train labels vs test predictions), clip durations, speed distribution
  fig_map_clips.png  one circuit: centreline + training clip trajectories, and lap coverage of the training labels
  fig_audio.png      engine-pitch salience (audio feature) of one clip with the true speed overlaid
  fig_yaw_speed.png  learned heading and speed vs telemetry on 3 validation clips
  fig_paths.png      6 validation clips on the map: truth vs retrieval start vs aligned start / path points
  fig_errors.png     start / span error CDFs on the grouped validation split, and per-circuit scores

  python -u make_figs.py --data_dir ../data --out ../report_figs
"""
import argparse
import os
import traceback

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from f1common import HELDOUT_TRACKS, TrackGeom, load_maps, nfc, score_predictions, true_path_points
from heldout_bank import load_clip

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "savefig.dpi": 200, "savefig.bbox": "tight"})
RNG = np.random.default_rng(0)


def short(t):
    return nfc(t).replace("2025_", "").replace("_", " ").title()


def frame_at(path, frac=0.5, width=640):
    import cv2
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(n * frac)))
    ok, fr = cap.read(); cap.release()
    if not ok:
        return None
    h = int(fr.shape[0] * width / fr.shape[1])
    return cv2.cvtColor(cv2.resize(fr, (width, h)), cv2.COLOR_BGR2RGB)


def video(data_dir, cid):
    for sp in ["train", "validation", "val", "test"]:
        p = os.path.join(data_dir, sp, cid + ".mp4")
        if os.path.exists(p):
            return p
    return None


def fig_frames(A):
    tr = A.train
    tracks = [t for t in ["2025_monaco", "2025_belgian", "2025_singapore", "2025_british", "2025_japanese",
                          "2025_las_vegas", "2025_italian", "2025_azerbaijan"] if t in set(tr.track)]
    tracks += [t for t in sorted(set(tr.track)) if t not in tracks][: 8 - len(tracks)]
    fig, ax = plt.subplots(2, 4, figsize=(13, 4.4))
    for a, t in zip(ax.ravel(), tracks):
        c = tr[(tr.track == t) & (tr.duration_s >= 8)].sample(1, random_state=1).clip_id.iloc[0]
        im = frame_at(video(A.data_dir, c))
        a.axis("off")
        if im is None:
            continue
        H, W = im.shape[:2]
        a.imshow(im)
        a.add_patch(plt.Rectangle((0, 0.06 * H), W - 1, 0.39 * H, fill=False, ec="lime", lw=1.2))
        a.add_patch(plt.Rectangle((0.15 * W, 0.55 * H), 0.70 * W, 0.45 * H - 1, fill=False, ec="orange", lw=1.2, ls="--"))
        a.set_title(short(t))
    fig.suptitle("Onboard frames (middle frame of one training clip per circuit). Green: scenery band used for frame "
                 "thumbnails / exact matching; orange dashed: car & helmet crop used for the team clusters", fontsize=9)
    fig.savefig(f"{A.out}/fig_frames.png"); plt.close(fig)


def fig_data(A):
    tr = A.train
    tracks = sorted(set(A.geoms))
    ntr = tr.track.value_counts().reindex(tracks).fillna(0)
    sub = pd.read_csv(A.sub, encoding="utf-8"); sub["track"] = sub.track.map(nfc)
    nte = sub.track.value_counts().reindex(tracks).fillna(0)
    order = np.argsort(-(ntr.to_numpy() + nte.to_numpy()))
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6), gridspec_kw=dict(width_ratios=[2.6, 1, 1]))
    x = np.arange(len(tracks))
    ax[0].bar(x - 0.2, ntr.to_numpy()[order], 0.4, label="train clips (labelled)")
    cols = ["tab:red" if tracks[i] in HELDOUT_TRACKS else "tab:orange" for i in order]
    ax[0].bar(x + 0.2, nte.to_numpy()[order], 0.4, color=cols, label="test clips (our predicted circuit)")
    ax[0].set_xticks(x); ax[0].set_xticklabels([short(tracks[i]) for i in order], rotation=60, ha="right")
    ax[0].plot([], [], "s", color="tab:red", label="unseen circuit (no training labels)")
    ax[0].legend(fontsize=8); ax[0].set_ylabel("clips"); ax[0].set_title("(a) clips per circuit")
    ax[1].hist(tr.duration_s, bins=30, color="tab:blue"); ax[1].set_xlabel("clip duration (s)"); ax[1].set_title("(b) durations (train)")
    ax[2].hist(A.tel.speed_mps * 3.6, bins=60, color="tab:green"); ax[2].set_xlabel("speed (km/h)")
    ax[2].set_title("(c) telemetry speed (train)")
    fig.tight_layout(); fig.savefig(f"{A.out}/fig_data.png"); plt.close(fig)


def fig_map(A):
    t = "2025_monaco" if "2025_monaco" in A.geoms else sorted(A.geoms)[0]
    g = A.geoms[t]
    cl = A.train[A.train.track == t]
    s = g.s[:-1]; cov = np.zeros(len(s))
    for _, r in cl.iterrows():
        a, b = g.frac_to_s(r.fraction_start), g.frac_to_s(r.fraction_end)
        cov[(s >= a) & (s <= b)] += 1
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[1.2, 1]))
    ax[0].plot(g.x, g.y, color="0.85", lw=9, zorder=0)
    sc = ax[0].scatter(g.x[:-1], g.y[:-1], c=cov, s=6, cmap="viridis", zorder=1)
    plt.colorbar(sc, ax=ax[0], shrink=0.7, label="training clips covering the point")
    x0, y0 = g.xy_at(0.0); ax[0].plot(x0, y0, "r*", ms=13, zorder=2, label="start/finish line (fraction 0)")
    for f in (0.25, 0.5, 0.75):
        xf, yf = g.xy_at(g.frac_to_s(f)); ax[0].annotate(f"{f:g}", (xf, yf), fontsize=8, xytext=(6, 6), textcoords="offset points")
    ax[0].legend(fontsize=7, loc="lower left"); ax[0].set_aspect("equal"); ax[0].axis("off")
    ax[0].set_title(f"(a) {short(t)} map coloured by label coverage ({len(cl)} training clips)")
    fr = A.tel[A.tel.clip_id.isin(set(cl.clip_id))].track_fraction
    ax[1].hist(fr, bins=100, color="tab:purple")
    ax[1].set_xlabel("track fraction"); ax[1].set_ylabel("telemetry samples")
    ax[1].set_title(f"(b) lap coverage of the {short(t)} training clips")
    fig.tight_layout(); fig.savefig(f"{A.out}/fig_map_clips.png"); plt.close(fig)


def fig_audio(A):
    tr = A.train[A.train.duration_s >= 10]
    best = None
    for c in tr.sample(min(300, len(tr)), random_state=3).clip_id:
        f = f"{A.audio_dir}/{c}.npz"
        if not os.path.exists(f) or c not in A.telg.groups:
            continue
        v = A.telg.get_group(c).speed_mps
        if v.max() - v.min() > 30:
            best = c; break
    if best is None:
        print("[figs] audio: no suitable clip"); return
    d = np.load(f"{A.audio_dir}/{best}.npz"); S = d["A"][:, :320].astype(float).T; t = d["t"].astype(float)
    F0 = np.exp(np.linspace(np.log(60), np.log(1000), 320))
    tc = A.telg.get_group(best)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.pcolormesh(t, F0, np.clip(S, 0, None), shading="auto", cmap="magma")
    ax.set_yscale("log"); ax.set_ylabel("pitch candidate (Hz)"); ax.set_xlabel("time (s)")
    a2 = ax.twinx(); a2.plot(tc.t_s, tc.speed_mps * 3.6, color="cyan", lw=1.5); a2.set_ylabel("true speed (km/h)", color="cyan")
    tr_ = A.train.set_index("clip_id").loc[best]
    ax.set_title(f"Harmonic-salience audio feature ({short(tr_.track)} clip): the engine-pitch ridges rise with speed "
                 f"within a gear and drop at each upshift")
    fig.tight_layout(); fig.savefig(f"{A.out}/fig_audio.png"); plt.close(fig)


def fig_yaw(A):
    ids = [c for c in A.val_ids if c in A.telg.groups and os.path.exists(f"{A.yaw_dir}/{c}.npz")]
    cands = []
    for c in RNG.permutation(ids)[:400]:
        h = np.degrees(np.unwrap(np.radians(A.telg.get_group(c).heading_deg.to_numpy())))
        if np.ptp(h) > 70:
            cands.append(c)
        if len(cands) == 3:
            break
    fig, ax = plt.subplots(2, len(cands), figsize=(4 * len(cands), 5.2), squeeze=False)
    for j, c in enumerate(cands):
        tc = A.telg.get_group(c); y = load_clip(A.yaw_dir, c, 1.0)
        h = np.degrees(np.unwrap(np.radians(tc.heading_deg.to_numpy()))); h = h - h[0]
        hp = np.interp(tc.t_s, y.t, y.h)
        sgn = 1.0 if np.dot(hp, h) >= 0 else -1.0
        ax[0, j].plot(tc.t_s, sgn * h, "k", lw=1.5, label="telemetry")
        ax[0, j].plot(y.t, y.h, "tab:blue", lw=1.2, label="learned (flow + audio)")
        ax[0, j].set_title(f"{short(A.c2t[c])}: heading change (deg)"); ax[0, j].legend(fontsize=7)
        ax[1, j].plot(tc.t_s, tc.speed_mps * 3.6, "k", lw=1.5, label="telemetry")
        if y.spd is not None:
            ax[1, j].plot(y.spd[0], y.spd[1] * 3.6, "tab:orange", lw=1.2, label="learned (flow + audio)")
        ax[1, j].set_title("speed (km/h)"); ax[1, j].set_xlabel("time (s)"); ax[1, j].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{A.out}/fig_yaw_speed.png"); plt.close(fig)


def score_rows(A, path):
    df = pd.read_csv(path, encoding="utf-8"); df["track"] = df.track.map(nfc)
    ids = [c for c in df.clip_id if c in A.truth.index and c in A.tps]
    return score_predictions(df.set_index("clip_id"), A.truth.loc[ids], A.L, A.tps), df.set_index("clip_id")


def fig_paths(A):
    from f1common import PATH_FRACS
    s0, r0 = score_rows(A, A.inp); s1, r1 = score_rows(A, A.aligned)
    ids = s0.index.intersection(s1.index)
    ok = ids[(s0.loc[ids].track_ok & s1.loc[ids].track_ok).to_numpy()]
    imp = (s0.loc[ok].e_start_m - s1.loc[ok].e_start_m)
    good = imp[(s0.loc[ok].e_start_m > 30) & (s1.loc[ok].e_start_m < 10)].sort_values(ascending=False).index[:3].tolist()
    med = s1.loc[ok].e_start_m.median()
    typ = (s1.loc[ok].e_start_m - med).abs().sort_values().index[:20]
    typ = [c for c in typ if c not in good][:6 - len(good)]
    fig, ax = plt.subplots(2, 3, figsize=(13, 8.4))
    for a, c in zip(ax.ravel(), good + typ):
        t = A.c2t[c]; g = A.geoms[t]; tr = A.truth.loc[c]; tc = A.telg.get_group(c)
        sa, sb = g.frac_to_s(tr.fraction_start), g.frac_to_s(tr.fraction_end)
        tx, ty = g.xy_at(np.linspace(sa, sb, 200))
        pf = np.interp(PATH_FRACS * tr.duration_s, tc.t_s, tc.track_fraction)
        px, py = g.xy_at(g.frac_to_s(pf))
        cx, cy = 0.5 * (tx.max() + tx.min()), 0.5 * (ty.max() + ty.min())
        R = max(np.ptp(tx), np.ptp(ty)) / 2 + 150
        a.plot(g.x, g.y, color="0.85", lw=6, zorder=0)
        a.plot(tx, ty, "k", lw=2.2, zorder=1, label="true clip extent")
        a.plot(px, py, "ks", ms=6, mfc="none", zorder=2, label="true path points")
        a.plot(tx[0], ty[0], "k*", ms=13, zorder=3, label="true start")
        for r, col, nm, mk in ((r0, "0.45", "retrieval", "x"), (r1, "tab:blue", "aligned", "o")):
            row = r.loc[c]; sx, sy = g.xy_at(g.frac_to_s(row.fraction_start))
            a.plot(sx, sy, mk, color=col, ms=10, mew=2.5, mfc="none" if mk == "o" else col, zorder=4, label=f"{nm} start")
        row = r1.loc[c]
        a.plot([row[f"x{i}"] for i in range(1, 7)], [row[f"y{i}"] for i in range(1, 7)], ".", color="tab:blue", ms=8,
               zorder=5, label="aligned path points")
        a.set_xlim(cx - R, cx + R); a.set_ylim(cy - R, cy + R); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"{short(t)}: start err {s0.loc[c].e_start_m:.0f} m -> {s1.loc[c].e_start_m:.0f} m, "
                    f"score {s0.loc[c].score:.2f} -> {s1.loc[c].score:.2f}")
    ax[0, 0].legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(f"{A.out}/fig_paths.png"); plt.close(fig)


def fig_errors(A):
    sets = [("retrieval (svoteP)", A.inp), ("aligned, kappa 0.94-1.06", A.aligned)]
    for nm, p in (("aligned, kappa 0.90-1.10", "../feats/s61D_val.csv"), ("aligned, kappa 0.86-1.14", "../feats/s61E_val.csv")):
        if os.path.exists(p):
            sets.append((nm, p))
    res = [(nm,) + score_rows(A, p) for nm, p in sets]
    ids = sorted(set.intersection(*[set(s.index) for _, s, _ in res]))
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw=dict(width_ratios=[1, 1, 1.6]))
    COL = ["0.45", "tab:blue", "tab:orange", "tab:green"]
    for (nm, s, _), cc in zip(res, COL):
        s = s.loc[ids]; ok = s[s.track_ok]
        for k, col in ((0, "e_start_m"), (1, "e_span_m")):
            v = np.sort(ok[col].to_numpy())
            ax[k].plot(v, np.arange(1, len(v) + 1) / len(v), color=cc, label=f"{nm} (med {np.median(v):.1f} m)")
    for k, (nm, lim) in enumerate((("start error (m)", 100), ("span error (m)", 60))):
        ax[k].set_xscale("symlog", linthresh=5); ax[k].set_xlim(0, 1000); ax[k].axvline(lim, color="0.5", ls=":")
        ax[k].set_xlabel(nm); ax[k].set_ylabel("fraction of clips"); ax[k].legend(fontsize=7); ax[k].grid(alpha=0.3)
    ax[0].set_title("(a) start error CDF (dotted: zero-score threshold)"); ax[1].set_title("(b) span error CDF")
    HV = {"2025_hungarian", "2025_canadian", "2025_austrian"}     # held out of the bank by design (always wrong circuit)
    s = res[1][1].loc[[c for c in ids if A.c2t[c] not in HV]]; pc = s.groupby("track").score.mean().sort_values()
    b = res[0][1].loc[s.index].groupby("track").score.mean().reindex(pc.index)
    y = np.arange(len(pc))
    ax[2].barh(y - 0.2, b, 0.4, color="0.45", label="retrieval"); ax[2].barh(y + 0.2, pc, 0.4, color="tab:blue", label="aligned")
    ax[2].set_yticks(y); ax[2].set_yticklabels([short(t) for t in pc.index], fontsize=7); ax[2].set_xlim(0.6, 1.0)
    ax[2].set_xlabel("mean clip score"); ax[2].legend(fontsize=7); ax[2].set_title("(c) per-circuit validation score")
    fig.tight_layout(); fig.savefig(f"{A.out}/fig_errors.png"); plt.close(fig)
    print("[figs] validation summary:")
    for nm, s, _ in res:
        s = s.loc[ids]; ok = s[s.track_ok]
        sx = s[[A.c2t[c] not in HV for c in s.index]]
        print(f"   {nm:28s} excl. 3 held-out circuits: n={len(sx)} score {sx.score.mean():.4f}")
        print(f"   {nm:28s} n={len(s)} score {s.score.mean():.4f}  start med {ok.e_start_m.median():.1f} m  span med "
              f"{ok.e_span_m.median():.1f} m  s_start {ok.s_start.mean():.3f} s_span {ok.s_span.mean():.3f} s_path {ok.s_path.mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--out", default="../report_figs")
    ap.add_argument("--sub", default="../subs/final_v63_f.csv")
    ap.add_argument("--audio_dir", default="../feats/audiofeat/train")
    ap.add_argument("--yaw_dir", default="../feats/yaw_aens")
    ap.add_argument("--inp", default="../feats/ret_grpS_ft_val.csv")
    ap.add_argument("--aligned", default="../feats/s60A_val.csv")
    ap.add_argument("--only", default="")
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    maps = load_maps(f"{A.data_dir}/tracks", verbose=False)
    A.geoms = {t: TrackGeom(t, df) for t, df in maps.items()}
    A.L = {t: g.L for t, g in A.geoms.items()}
    A.train = pd.read_csv(f"{A.data_dir}/train.csv", encoding="utf-8"); A.train["track"] = A.train.track.map(nfc)
    A.c2t = dict(zip(A.train.clip_id, A.train.track))
    A.tel = pd.read_csv(f"{A.data_dir}/train_telemetry.csv").sort_values(["clip_id", "t_s"])
    A.telg = A.tel.groupby("clip_id")
    A.val_ids = [l.strip() for l in open(f"{A.data_dir}/val_grp_ids.txt") if l.strip()]
    A.truth = A.train.set_index("clip_id").loc[[c for c in A.val_ids if c in A.c2t]]
    A.tps = {c: true_path_points(A.telg.get_group(c), A.truth.loc[c, "duration_s"]) for c in A.truth.index if c in A.telg.groups}
    print(f"[figs] loaded: {len(A.train)} train clips, {len(A.tel)} telemetry rows, {len(A.tps)} validation clips", flush=True)
    figs = [("frames", fig_frames), ("data", fig_data), ("map", fig_map), ("audio", fig_audio), ("yaw", fig_yaw),
            ("paths", fig_paths), ("errors", fig_errors)]
    for i, (nm, fn) in enumerate(figs):
        if A.only and nm not in A.only.split(","):
            continue
        try:
            fn(A); print(f"[figs] {i+1}/{len(figs)} {nm} done", flush=True)
        except Exception:
            print(f"[figs] {i+1}/{len(figs)} {nm} FAILED"); traceback.print_exc()
    print(f"[figs] done -> {A.out}")


if __name__ == "__main__":
    main()
