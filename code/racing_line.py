"""Path points on the RACING LINE instead of the track centreline (seen circuits).

The path term compares our 6 points with the car's real (x, y) from telemetry, after a
similarity fit. Our points sit on the map centreline; the car drives the racing line,
up to several metres off it (apexes, track-outs). After the fit, that offset is shape
error, and the median path error is only ~8 m RMS over a ~600 m clip, so it matters.

Racing line per circuit = median telemetry (x, y) of training clips in 2 m bins of lap
position (track_fraction -> s); bins without data fall back to the centreline offset
interpolated from neighbours, then lightly smoothed. Held-out circuits (no telemetry)
keep the centreline.

eval (validation clips, racing line built WITHOUT them):
  centreline / racing line  x  (our predicted positions | perfect positions from telemetry)
test: move the path points of the seen rows of a submission onto the racing line.

  python racing_line.py --mode eval --pred ../feats/ret_joint_val.csv
  python racing_line.py --mode test --sub ../subs/sub_v22_w0.5.csv --heldout_csv ../subs/sub_heldout_bank_v19.csv --out ../subs/sub_v25.csv
"""
import argparse
import pickle

import numpy as np
import pandas as pd

from f1common import PATH_FRACS, SUB_COLS, nfc, score_predictions, true_path_points


def build_lines(tel, tr, geo, exclude=(), bin_m=2.0, smooth_m=6.0):
    t = tel[~tel.clip_id.isin(set(exclude))].merge(tr[["clip_id", "track"]], on="clip_id")
    lines = {}
    for trk, d in t.groupby("track"):
        if trk not in geo:
            continue
        g = geo[trk]
        s = g.frac_to_s(d.track_fraction.to_numpy()) % g.L
        nb = int(np.ceil(g.L / bin_m)); b = np.minimum((s / bin_m).astype(int), nb - 1)
        sb = (np.arange(nb) + 0.5) * bin_m
        cx, cy = g.xy_at(sb)
        # telemetry x/y may be in a per-clip frame: similarity-align EACH clip to the centreline
        # points at its lap positions, keep the residual = local offset from the centreline
        mx, my = g.xy_at(s)
        A = np.zeros((len(d), 2))
        for _, ii in d.groupby("clip_id").indices.items():
            P = np.stack([d.x_m.to_numpy()[ii], d.y_m.to_numpy()[ii]], 1); Q = np.stack([mx[ii], my[ii]], 1)
            if len(ii) < 5:
                A[ii] = Q; continue
            mp, mq = P.mean(0), Q.mean(0); Pc, Qc = P - mp, Q - mq
            U, S_, Vt = np.linalg.svd(Qc.T @ Pc); D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
            Rm = U @ D @ Vt; sc = (S_ * np.diag(D)).sum() / max((Pc ** 2).sum(), 1e-9)
            A[ii] = (sc * (Rm @ Pc.T)).T + mq
        df = pd.DataFrame(dict(b=b, dx=A[:, 0] - mx, dy=A[:, 1] - my))
        m = df.groupby("b")[["dx", "dy"]].median()
        n = df.groupby("b").size()
        ok = m.index[n.reindex(m.index) >= 3]
        dx = np.full(nb, np.nan); dy = np.full(nb, np.nan)
        dx[ok] = m.loc[ok, "dx"]; dy[ok] = m.loc[ok, "dy"]
        cov = np.isfinite(dx).mean()
        if cov < 0.5:
            continue
        idx = np.arange(nb); good = np.isfinite(dx)
        dx = np.interp(idx, idx[good], dx[good], period=nb); dy = np.interp(idx, idx[good], dy[good], period=nb)
        k = max(int(smooth_m / bin_m), 1); ker = np.ones(2 * k + 1) / (2 * k + 1)
        pad = lambda a: np.concatenate([a[-k:], a, a[:k]])
        dx = np.convolve(pad(dx), ker, mode="valid"); dy = np.convolve(pad(dy), ker, mode="valid")
        off = np.hypot(dx, dy)
        lines[trk] = dict(sb=sb, x=cx + dx, y=cy + dy, cov=cov, off_med=float(np.median(off)), off_p90=float(np.percentile(off, 90)))
    return lines


def project_s(g, px, py):
    """lap position of each point = nearest centreline sample."""
    P = np.stack([g.x, g.y], 1)
    out = []
    for x, y in zip(px, py):
        out.append(g.s[int(np.argmin((P[:, 0] - x) ** 2 + (P[:, 1] - y) ** 2))])
    return np.array(out)


def to_line(row, g, ln, s=None):
    xs = np.array([row[f"x{i}"] for i in range(1, 7)], float); ys = np.array([row[f"y{i}"] for i in range(1, 7)], float)
    if s is None:
        s = project_s(g, xs, ys)
    s = s % g.L
    out = row.copy()
    nx = np.interp(s, ln["sb"], ln["x"], period=g.L); ny = np.interp(s, ln["sb"], ln["y"], period=g.L)
    for i in range(6):
        out[f"x{i+1}"] = float(nx[i]); out[f"y{i+1}"] = float(ny[i])
    return out


def on_centre(row, g, s):
    out = row.copy(); x, y = g.xy_at(s % g.L)
    for i in range(6):
        out[f"x{i+1}"] = float(x[i]); out[f"y{i+1}"] = float(y[i])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "test"], required=True)
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--priors", default="../feats/priors_full.pkl")
    ap.add_argument("--pred", default="../feats/ret_joint_val.csv")
    ap.add_argument("--sub", default=None)
    ap.add_argument("--heldout_csv", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--smooth_m", type=float, default=6.0)
    a = ap.parse_args()
    pri = pickle.load(open(a.priors, "rb"))
    geo = {t: r["geom"] for t, r in pri["tracks"].items()}
    tr = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc)
    tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m", "track_fraction"])
    pd.set_option("display.width", 200)
    if a.mode == "test":
        lines = build_lines(tel, tr, geo, smooth_m=a.smooth_m)
        s = pd.read_csv(a.sub, encoding="utf-8"); s["track"] = s.track.map(nfc)
        ho = set(pd.read_csv(a.heldout_csv).clip_id) if a.heldout_csv else set()
        rows, n = [], 0
        for _, r in s.iterrows():
            if r.clip_id in ho or r.track not in lines:
                rows.append(r); continue
            rows.append(to_line(r, geo[r.track], lines[r.track])); n += 1
        out = pd.DataFrame(rows)[SUB_COLS]
        out.to_csv(a.out, index=False, encoding="utf-8")
        print(f"[rl] moved the path points of {n} seen rows onto the racing line -> {a.out}")
        return
    val = [l.strip() for l in open(f"{a.data_dir}/val_ids.txt") if l.strip()]
    lines = build_lines(tel, tr, geo, exclude=val, smooth_m=a.smooth_m)
    print("[rl] racing line vs centreline offset per circuit (m): " + ", ".join(
        f"{t.replace('2025_', '')} {v['off_med']:.1f}/{v['off_p90']:.1f}" for t, v in sorted(lines.items())))
    pred = pd.read_csv(a.pred, encoding="utf-8"); pred["track"] = pred.track.map(nfc)
    trs = tr.set_index("clip_id")
    pred = pred[pred.clip_id.isin(trs.index) & (pred.track == trs.track.reindex(pred.clip_id).values) & pred.track.isin(lines)]
    ids = pred.clip_id.tolist()
    tv = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
    truth = trs.loc[ids]
    tps = {c: true_path_points(tv.get_group(c), truth.loc[c, "duration_s"]) for c in ids}
    var = {k: [] for k in ("centre, ours", "racing line, ours", "centre, perfect s", "racing line, perfect s")}
    for _, r in pred.iterrows():
        g = geo[r.track]; ln = lines[r.track]; c = r.clip_id; q = tv.get_group(c)
        s_true = g.frac_to_s(np.interp(PATH_FRACS * truth.loc[c, "duration_s"], q.t_s.to_numpy(), q.track_fraction.to_numpy()))
        var["centre, ours"].append(r)
        var["racing line, ours"].append(to_line(r, g, ln))
        var["centre, perfect s"].append(on_centre(r, g, s_true))
        var["racing line, perfect s"].append(to_line(r, g, ln, s=s_true))
    lengths = {t: g.L for t, g in geo.items()}
    rows = []
    for k, v in var.items():
        p = pd.DataFrame(v).set_index("clip_id")[SUB_COLS[1:]]
        sc = score_predictions(p, truth, lengths, tps)
        rows.append(dict(path=k, s_path=sc.s_path.mean(), path_err_med=sc.e_path.median(), score=sc.score.mean()))
    print(f"\n==== path points: centreline vs racing line, {len(ids)} seen validation clips ====")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
