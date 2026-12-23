"""Build per-track priors for the baseline matcher.

For every circuit:
  * geometry resampled at 1 m (heading psi(s), curvature kappa(s), x, y)
  * an empirical speed profile v(s) from train telemetry (qualifying laps)
  * a lap-simulation speed profile fitted on the seen tracks (used for the
    held-out circuits, which have maps but no training clips)
  * the number of training clips (used as a track prior)

Usage:
  python build_priors.py --data_dir DATA --out priors_full.pkl
  python build_priors.py --data_dir DATA --out priors_val.pkl \
      --exclude_clips val_ids.txt --holdout_tracks 2025_hungarian,2025_canadian,2025_austrian
"""
import argparse
import pickle
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from f1common import TRACK_IDS, TrackGeom, circ_smooth, load_maps, nfc

FIT_DS = 5.0  # metres, grid for speed profiles and the lap-sim fit


# ----------------------------------------------------------------------------
# Lap simulation: grip-limited corner speeds + accel/brake envelopes
# ----------------------------------------------------------------------------
def unpack(theta):
    a0, k, vmax, c0, c1, b0, b1 = np.exp(theta)
    return a0, k, vmax, c0, c1, b0, b1


def lapsim(kappa, ds, theta):
    """Quasi-steady-state lap speed (m/s) on a closed loop sampled every ds m."""
    a0, k, vmax, c0, c1, b0, b1 = unpack(theta)
    ak = np.abs(kappa)
    with np.errstate(divide="ignore", invalid="ignore"):
        vlim = np.where(ak > k + 1e-6, np.sqrt(a0 / np.maximum(ak - k, 1e-9)), vmax)
    vlim = np.minimum(vlim, vmax)
    n = len(vlim)
    v3 = np.tile(vlim, 3)
    # forward (acceleration) pass
    f = v3.copy()
    for i in range(1, 3 * n):
        a = max(c0 - c1 * f[i - 1] ** 2, 0.1)
        f[i] = min(f[i], np.sqrt(f[i - 1] ** 2 + 2 * a * ds))
    # backward (braking) pass
    b = f.copy()
    for i in range(3 * n - 2, -1, -1):
        a = b0 + b1 * b[i + 1] ** 2
        b[i] = min(b[i], np.sqrt(b[i + 1] ** 2 + 2 * a * ds))
    return b[n:2 * n]


THETA0 = np.log([15.0, 0.0055, 92.0, 12.0, 0.0014, 12.0, 0.0055])


def fit_lapsim(kappas, vemps):
    def obj(theta):
        err = 0.0
        for ka, ve in zip(kappas, vemps):
            vs = lapsim(ka, FIT_DS, theta)
            err += np.mean((vs - ve) ** 2)
        return err / len(kappas)

    t0 = time.time()
    res = minimize(obj, THETA0, method="Nelder-Mead",
                   options=dict(maxiter=1500, xatol=1e-3, fatol=1e-3))
    print(f"[lapsim] fit done in {time.time()-t0:.0f}s, rms speed error {np.sqrt(res.fun):.2f} m/s")
    names = ["a0", "k", "vmax", "c0", "c1", "b0", "b1"]
    print("[lapsim] params: " + ", ".join(f"{n}={v:.4g}" for n, v in zip(names, unpack(res.x))))
    return res.x


def coarse(g, arr):
    """Sample a 1 m-grid array of TrackGeom onto the FIT_DS grid (closed loop)."""
    s5 = np.arange(0, g.L - 1e-6, FIT_DS)
    return s5, np.interp(s5, g.s, arr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude_clips", default=None, help="txt with clip ids to leave out (local validation)")
    ap.add_argument("--holdout_tracks", default="", help="comma list of seen tracks to treat as unseen")
    args = ap.parse_args()
    holdout = [nfc(t) for t in args.holdout_tracks.split(",") if t]

    maps = load_maps(f"{args.data_dir}/tracks")
    geoms = {t: TrackGeom(t, df) for t, df in maps.items()}
    for t, g in geoms.items():
        print(f"[geom] {t:22s} L={g.L:7.1f} m  total turn={g.total_turn_deg:+7.1f} deg")

    train = pd.read_csv(f"{args.data_dir}/train.csv", encoding="utf-8")
    train["track"] = train["track"].map(nfc)
    if args.exclude_clips:
        ex = set(pd.read_csv(args.exclude_clips, header=None)[0].astype(str))
        train = train[~train.clip_id.isin(ex)]
        print(f"[train] excluding {len(ex)} clips -> {len(train)} clips used")
    train = train[~train.track.isin(holdout)]
    counts = train.track.value_counts().to_dict()

    print("[tel] reading telemetry ...", flush=True)
    t0 = time.time()
    tel = pd.read_csv(f"{args.data_dir}/train_telemetry.csv",
                      usecols=["clip_id", "speed_mps", "track_fraction"],
                      dtype={"clip_id": "category", "speed_mps": "float32", "track_fraction": "float32"})
    print(f"[tel] {len(tel):,} rows in {time.time()-t0:.0f}s", flush=True)
    tel = tel[tel.clip_id.isin(set(train.clip_id))]
    tel["track"] = tel.clip_id.astype(str).map(dict(zip(train.clip_id, train.track)))

    vemp = {}
    for t, grp in tel.groupby("track"):
        g = geoms[t]
        s = g.frac_to_s(grp.track_fraction.to_numpy())
        s5 = np.arange(0, g.L - 1e-6, FIT_DS)
        idx = np.clip((s / FIT_DS).astype(int), 0, len(s5) - 1)
        df = pd.DataFrame({"b": idx, "v": grp.speed_mps.to_numpy()})
        med = df.groupby("b")["v"].median()
        cnt = df.groupby("b")["v"].size()
        prof = np.full(len(s5), np.nan)
        prof[med.index.to_numpy()] = med.to_numpy()
        good = ~np.isnan(prof)
        cover = good.mean()
        # circular fill of gaps, then light smoothing
        xs = np.concatenate([s5[good] - g.L, s5[good], s5[good] + g.L])
        ys = np.tile(prof[good], 3)
        prof = circ_smooth(np.interp(s5, xs, ys), 1.0)
        vemp[t] = prof
        print(f"[speed] {t:22s} clips={counts.get(t,0):5d} coverage={100*cover:5.1f}%  "
              f"min/med/max = {prof.min():5.1f}/{np.median(prof):5.1f}/{prof.max():5.1f} m/s  "
              f"lap time {np.sum(FIT_DS/prof):6.1f}s  (median rows/bin {int(cnt.median())})", flush=True)

    # lap-sim fit on seen tracks
    fit_tracks = sorted(vemp)
    kap5 = [coarse(geoms[t], geoms[t].kappa)[1] for t in fit_tracks]
    theta = fit_lapsim(kap5, [vemp[t] for t in fit_tracks])

    out = {"tracks": {}, "theta": theta, "holdout": holdout, "counts": counts}
    for t, g in geoms.items():
        s5, k5 = coarse(g, g.kappa)
        vsim5 = lapsim(k5, FIT_DS, theta)
        rec = {"geom": g, "v_sim": np.interp(g.s, np.append(s5, g.L), np.append(vsim5, vsim5[0]))}
        if t in vemp:
            ve = vemp[t]
            rec["v_emp"] = np.interp(g.s, np.append(s5, g.L), np.append(ve, ve[0]))
            err = vsim5 - ve
            print(f"[lapsim vs emp] {t:22s} rms {np.sqrt(np.mean(err**2)):5.2f} m/s   "
                  f"lap time sim/emp {np.sum(FIT_DS/vsim5):6.1f}/{np.sum(FIT_DS/ve):6.1f}s")
        else:
            rec["v_emp"] = None
            print(f"[lapsim only ] {t:22s} lap time sim {np.sum(FIT_DS/vsim5):6.1f}s (no training clips)")
        out["tracks"][t] = rec
    with open(args.out, "wb") as f:
        pickle.dump(out, f)
    print(f"[done] wrote {args.out}")


if __name__ == "__main__":
    main()
