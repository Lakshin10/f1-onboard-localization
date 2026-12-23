"""Unseen circuits: rebuild the speed profile from the aligned test clips (self-calibration).

For every aligned clip of a circuit, its learned speed at each step is placed at s0 + kappa * d(t). Per 5 m bin the
robust (median) log-speed is taken over clips, smoothed, and blended with the lap-sim profile:
   log v_cal = lam * log v_clips + (1 - lam) * log v_sim   where the bin has >= min_clips clips, else log v_sim
(the lap-sim level is kept outside covered bins by matching the median ratio). Writes a priors pickle with v_sim
replaced for the given circuits.

  python calib_v.py --priors ../feats/priors_val.pkl --rows ../feats/fsP_align.csv --yaw_dir ../feats/yaw_mix3_h \
      --tracks 2025_hungarian,2025_canadian,2025_austrian --lam 1.0 --out ../feats/priors_val_cal.pkl
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from f1common import nfc
from speed_span import speed_curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--priors", required=True)
    ap.add_argument("--rows", required=True, help="aligned rows (bank_align output)")
    ap.add_argument("--yaw_dir", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--min_clips", type=int, default=5)
    ap.add_argument("--bin_m", type=float, default=5.0)
    ap.add_argument("--smooth_m", type=float, default=15.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pri = pickle.load(open(a.priors, "rb"))
    rows = pd.read_csv(a.rows, encoding="utf-8"); rows["track"] = rows.track.map(nfc)
    for t in [nfc(x) for x in a.tracks.split(",") if x]:
        rec = pri["tracks"][t]; g = rec["geom"]; L = g.L
        vs = rec["v_emp"] if rec["v_emp"] is not None else rec["v_sim"]
        nb = int(np.ceil(L / a.bin_m)); acc = [[] for _ in range(nb)]
        n = 0
        for _, r in rows[rows.track == t].iterrows():
            f = os.path.join(a.yaw_dir, r.clip_id + ".npz")
            sc = speed_curve(a.yaw_dir, r.clip_id) if os.path.exists(f) else None
            if sc is None:
                continue
            z = np.load(f)
            if "speed" not in z.files:
                continue
            tt0 = z["t"].astype(float); sp = np.maximum(z["speed"].astype(float), 5.0)
            tm = 0.5 * (tt0[1:len(sp) + 1] + tt0[:len(sp)])
            ttc, cumc, dur = sc
            D = float(np.interp(dur, ttc, cumc))
            s0 = r.fraction_start * L; span = max(r.fraction_end - r.fraction_start, 0) * L
            k = span / D if D > 1 else 1.0
            if not (0.85 < k < 1.15):
                continue
            keep = tm <= dur
            tm, sp = tm[keep], sp[keep]
            pos = s0 + k * np.interp(tm, ttc, cumc)
            b = (pos // a.bin_m).astype(int)
            seen = set()
            for bi, lv in zip(b, np.log(sp)):
                if 0 <= bi < nb and bi not in seen:   # one vote per clip per bin
                    acc[bi].append(lv); seen.add(bi)
            n += 1
        med = np.array([np.median(x) if len(x) >= a.min_clips else np.nan for x in acc])
        cov = np.isfinite(med)
        s_b = (np.arange(nb) + 0.5) * a.bin_m
        lvs = np.log(np.maximum(np.interp(s_b, g.s, vs), 5.0))
        off = np.nanmedian(med - lvs)                       # level of the clips relative to the lap-sim
        tgt = np.where(cov, med, lvs + off)
        tgt = gaussian_filter1d(tgt, a.smooth_m / a.bin_m, mode="wrap")
        lv_cal = a.lam * tgt + (1 - a.lam) * (lvs + off)
        v_new = np.exp(np.interp(g.s, s_b, lv_cal))
        rec["v_sim"] = v_new; rec["v_emp"] = None
        print(f"[calib] {t}: {n} clips, coverage {100 * cov.mean():.1f}% of {a.bin_m:g} m bins, clip/lap-sim speed ratio "
              f"{np.exp(off):.3f}, |log change| median {np.median(np.abs(lv_cal - lvs)):.3f}", flush=True)
    pickle.dump(pri, open(a.out, "wb"))
    print(f"[calib] wrote {a.out}")


if __name__ == "__main__":
    main()
