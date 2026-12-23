"""Held-out circuits: rebuild each circuit's speed profile from its own clips (transductive).

The matcher times a clip along a held-out circuit with the lap-SIMULATION speed
profile, which is only approximate (braking points, top speeds). Every clip on
that circuit has a position (start s0, speed scale alpha) and a learned speed
curve, so together they sample the real speed along the lap:

    s(t) = T^-1(T(s0) + alpha t),   v_obs(t) = learned speed
    v_hat(s) = median of v_obs in --bin_m bins, circular smoothing,
               bins with < --min_cov clips fall back to the scaled lap-sim profile

The new profile replaces v_sim of those circuits in a copy of the priors
(the original is kept as v_sim_orig); match.py then uses it unchanged.
eval: also compares lap-sim and rebuilt profiles with the TRUE profile from the
telemetry of the simulated held-out circuits.

  python calib_profile.py --priors ../feats/priors_val.pkl --priors_out ../feats/priors_val_cal.pkl \
     --cluster_csv ../feats/fs14_cluster.csv --tracks 2025_hungarian,2025_canadian,2025_austrian \
     --preds ../feats/fs14_2025_hungarian.csv,... --yaw_dir ../feats/yaw_ens_h --truth_data_dir ../data
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd

from f1common import circ_smooth, nfc


def T_of(g, v):
    v = np.maximum(v, 5.0)
    return np.concatenate([[0.0], np.cumsum(np.diff(g.s) / (0.5 * (v[1:] + v[:-1])))])


def binned(s, v, L, bin_m, n_ok, src):
    nb = int(np.ceil(L / bin_m))
    b = np.clip((s / bin_m).astype(int), 0, nb - 1)
    med = np.full(nb, np.nan); cnt = np.zeros(nb, int)
    df = pd.DataFrame(dict(b=b, v=v, c=src))
    for k, g in df.groupby("b"):
        cnt[k] = g.c.nunique()
        if cnt[k] >= n_ok:
            med[k] = g.v.median()
    return med, cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--priors", required=True)
    ap.add_argument("--priors_out", required=True)
    ap.add_argument("--cluster_csv", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--preds", required=True, help="match.py csvs per circuit (their *_diag.csv give alpha)")
    ap.add_argument("--yaw_dir", required=True)
    ap.add_argument("--bin_m", type=float, default=10.0)
    ap.add_argument("--min_cov", type=int, default=3)
    ap.add_argument("--smooth_m", type=float, default=25.0)
    ap.add_argument("--blend", type=float, default=1.0, help="1 = rebuilt profile where covered")
    ap.add_argument("--truth_data_dir", default=None, help="eval: compare with telemetry of these circuits")
    a = ap.parse_args()
    pri = pickle.load(open(a.priors, "rb"))
    tracks = [nfc(t) for t in a.tracks.split(",") if t]
    files = [f for f in a.preds.split(",") if f]
    cl = pd.read_csv(a.cluster_csv, encoding="utf-8")
    cl["track"] = cl.track.map(nfc)
    truth = None
    if a.truth_data_dir:
        tr = pd.read_csv(f"{a.truth_data_dir}/train.csv", encoding="utf-8")
        tr["track"] = tr.track.map(nfc)
        tr = tr[tr.track.isin(tracks)]
        tel = pd.read_csv(f"{a.truth_data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "speed_mps"])
        truth = (tr, tel[tel.clip_id.isin(set(tr.clip_id))].sort_values(["clip_id", "t_s"]))
    rows = []
    for t, f in zip(tracks, files):
        rec = pri["tracks"][t]; g = rec["geom"]; L = g.L
        vs = np.maximum(rec["v_sim"] if rec.get("v_sim_orig") is None else rec["v_sim_orig"], 5.0)
        T = T_of(g, rec["v_sim"])           # timing the clips were matched with
        dg = pd.read_csv(f.replace(".csv", "_diag.csv"), encoding="utf-8").set_index("clip_id")
        sub = cl[cl.track == t]
        S, V, C = [], [], []
        for _, r in sub.iterrows():
            fz = os.path.join(a.yaw_dir, r.clip_id + ".npz")
            if not os.path.exists(fz) or r.clip_id not in dg.index:
                continue
            z = np.load(fz)
            if "speed" not in z.files:
                continue
            tt = z["t"].astype(float); m = min(len(z["speed"]), len(tt) - 1)
            mid = 0.5 * (tt[1:m + 1] + tt[:m]) - tt[0]
            al = float(dg.loc[r.clip_id, "alpha"]) if np.isfinite(dg.loc[r.clip_id, "alpha"]) else 1.0
            T0 = np.interp(r.fraction_start * L, g.s, T)
            st = np.interp(np.minimum(T0 + al * mid, T[-1]), T, g.s)
            S.append(st); V.append(z["speed"][:m].astype(float)); C.append(np.full(m, len(C)))
        if not S:
            print(f"[cal] {t}: no clips with speed, unchanged"); continue
        S = np.concatenate(S); V = np.concatenate(V); C = np.concatenate(C)
        med, cnt = binned(S, V, L, a.bin_m, a.min_cov, C)
        sb = (np.arange(len(med)) + 0.5) * a.bin_m
        vs_b = np.interp(sb, g.s, vs)
        scale = np.nanmedian(med / vs_b)
        fill = np.where(np.isfinite(med), med, scale * vs_b)
        fill = circ_smooth(fill, a.smooth_m / a.bin_m)
        v_hat = np.interp(g.s, sb, fill, period=L)
        cov = np.interp(g.s, sb, (np.isfinite(med)).astype(float), period=L)
        v_new = np.maximum(cov * (a.blend * v_hat + (1 - a.blend) * vs) + (1 - cov) * (scale * vs), 5.0)
        if rec.get("v_sim_orig") is None:
            rec["v_sim_orig"] = rec["v_sim"]
        rec["v_sim"] = v_new
        info = dict(track=t, clips=len(set(C.tolist())), coverage=float(np.isfinite(med).mean()), sim_scale=float(scale),
                    lap_time_sim=float(T_of(g, vs)[-1]), lap_time_new=float(T_of(g, v_new)[-1]))
        if truth is not None:
            trt, tel = truth
            tS, tV = [], []
            for _, r in trt[trt.track == t].iterrows():
                if r.clip_id not in set(tel.clip_id):
                    continue
                q = tel[tel.clip_id == r.clip_id]
                ts = q.t_s.to_numpy(); v = q.speed_mps.to_numpy()
                d = np.concatenate([[0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(ts))])
                tS.append(np.minimum(r.fraction_start * L + d, L - 1e-6)); tV.append(v)
            if tS:
                tmed, _ = binned(np.concatenate(tS), np.concatenate(tV), L, a.bin_m, 1,
                                 np.concatenate([np.full(len(x), i) for i, x in enumerate(tS)]))
                ok = np.isfinite(tmed)
                vn_b = np.interp(sb, g.s, v_new)
                info.update(true_bins=float(ok.mean()),
                            err_sim=float(np.median(np.abs(np.log(vs_b[ok] / tmed[ok])))),
                            err_sim_scaled=float(np.median(np.abs(np.log(scale * vs_b[ok] / tmed[ok])))),
                            err_new=float(np.median(np.abs(np.log(vn_b[ok] / tmed[ok])))),
                            laptime_err_sim=float(abs(np.sum(a.bin_m / vs_b[ok]) - np.sum(a.bin_m / tmed[ok])) / np.sum(a.bin_m / tmed[ok])),
                            laptime_err_new=float(abs(np.sum(a.bin_m / vn_b[ok]) - np.sum(a.bin_m / tmed[ok])) / np.sum(a.bin_m / tmed[ok])))
        rows.append(info)
    pickle.dump(pri, open(a.priors_out, "wb"))
    pd.set_option("display.width", 220)
    print("\n==== rebuilt speed profiles (err_* = median |log(v / v_true)| per 10 m bin; laptime_err over covered bins) ====")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"[cal] wrote {a.priors_out}")


if __name__ == "__main__":
    main()
