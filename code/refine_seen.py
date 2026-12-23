"""Refine seen-circuit clips: retrieval estimate + learned yaw + learned speed.

For each clip retrieval placed on a seen circuit (vote share >= --share_thr):
  prior from retrieval : start s0_r, speed scale a_r (from its start/end)
  prior from learned speed (if present): a_l = scale that makes the clip's
        learned distance fit the circuit's speed profile
  yaw evidence         : mse between learned heading and the map heading over
        a grid  s0 in s0_r +- 30 m,  a in [0.85, 1.15]
  cost = mse/(2 sy^2) + (s0-s0_r)^2/(2 sr^2) + (a-a_r)^2/(2*0.1^2) + (a-a_l)^2/(2 sl^2)
eval: grid over (sy, sr, sl) incl. "off" settings, scored with the Kaggle
      metric on validation clips -> best config in <out>_config.json
test: apply the config to the seen rows of --pred_csv, keep all other rows.
"""
import argparse
import itertools
import json
import os
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd

import match as M
from f1common import PATH_FRACS, SUB_COLS, check_submission, nfc, score_predictions, true_path_points

M.G["args"] = SimpleNamespace(fit_drift=False)
S_OFF = np.arange(-30, 30.01, 1.5)
ALPHAS = np.linspace(0.85, 1.15, 25)
INF = float("inf")


def tables(priors):
    out = {}
    for t, rec in priors["tracks"].items():
        g = rec["geom"]
        v = np.maximum(rec["v_emp"] if rec["v_emp"] is not None else rec["v_sim"], 5.0)
        T = np.concatenate([[0.0], np.cumsum(np.diff(g.s) / (0.5 * (v[1:] + v[:-1])))])
        out[t] = dict(g=g, s=g.s, T=T, psi=np.degrees(g.psi), L=g.L)
    return out


def prep_clip(trk, row, yaw_dir, cid, gain, dt=0.2):
    f = os.path.join(yaw_dir, cid + ".npz")
    if not os.path.exists(f):
        return None
    d = np.load(f)
    t = d["t"]; yaw = d["yaw"].astype(float) * gain
    h = np.concatenate([[0.0], np.cumsum(yaw)])
    D = (int(d["n_raw_frames"]) - 1) / float(d["native_fps"])
    tau = np.append(np.arange(0, D, dt), D)
    hobs = np.interp(tau, t[: len(h)], h)
    g, T, s = trk["g"], trk["T"], trk["s"]
    s0r = float(g.frac_to_s(row["fraction_start"])); ser = float(g.frac_to_s(row["fraction_end"]))
    T0 = np.interp(s0r, s, T)
    a_r = float(np.clip((np.interp(ser, s, T) - T0) / max(D, 1e-6), 0.8, 1.2))
    a_l = np.nan
    if "speed" in d.files:
        dist = float((d["speed"].astype(float) * np.diff(t)[: len(d["speed"])]).sum())
        a_l = float(np.clip((np.interp(min(s0r + dist, trk["L"]), s, T) - T0) / max(D, 1e-6), 0.7, 1.3))
    s0g = np.clip(s0r + S_OFF, 0, trk["L"] - 1)
    mse, _ = M.hyp_errors(trk, tau, hobs, s0g, ALPHAS)
    return dict(D=D, s0r=s0r, a_r=a_r, a_l=a_l, s0g=s0g, mse=mse)


def choose(c, sy, sr, sl):
    cost = np.zeros_like(c["mse"])
    if np.isfinite(sy):
        cost += c["mse"] / (2 * sy ** 2)
    cost += ((c["s0g"] - c["s0r"]) ** 2 / (2 * sr ** 2))[:, None]
    cost += ((ALPHAS - c["a_r"]) ** 2 / (2 * 0.1 ** 2))[None, :]
    if np.isfinite(sl) and np.isfinite(c["a_l"]):
        cost += ((ALPHAS - c["a_l"]) ** 2 / (2 * sl ** 2))[None, :]
    cost[~np.isfinite(c["mse"])] = np.inf
    if not np.isfinite(cost).any():
        return c["s0r"], c["a_r"]
    i, j = np.unravel_index(np.argmin(cost), cost.shape)
    return float(c["s0g"][i]), float(ALPHAS[j])


def make_row(trk, tid, cid, D, s0, a):
    g, T, s = trk["g"], trk["T"], trk["s"]
    T0 = np.interp(s0, s, T)
    se = np.interp(min(T0 + a * D, T[-1]), T, s)
    px, py = g.xy_at(np.interp(np.minimum(T0 + a * PATH_FRACS * D, T[-1]), T, s))
    r = dict(clip_id=cid, track=tid, fraction_start=float(g.s_to_frac(s0)), fraction_end=float(g.s_to_frac(se)))
    for k in range(6):
        r[f"x{k+1}"] = px[k]; r[f"y{k+1}"] = py[k]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "test"], required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--priors", required=True)
    ap.add_argument("--pred_csv", required=True)
    ap.add_argument("--diag_csv", required=True)
    ap.add_argument("--share_thr", type=float, required=True)
    ap.add_argument("--yaw_dir", required=True)
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--exclude_tracks", default="", help="eval: simulated unseen circuits (skipped)")
    ap.add_argument("--config", default=None, help="test: json written by eval")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pri = pickle.load(open(a.priors, "rb")); trk = tables(pri)
    pred = pd.read_csv(a.pred_csv, encoding="utf-8"); pred["track"] = pred.track.map(nfc)
    dg = pd.read_csv(a.diag_csv, encoding="utf-8").set_index("clip_id")
    seen = pred[pred.clip_id.map(dg.share) >= a.share_thr]
    excl = set(nfc(t) for t in a.exclude_tracks.split(",") if t)
    truth = None
    if a.mode == "eval":
        train = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); train["track"] = train.track.map(nfc)
        truth = train.set_index("clip_id")
        seen = seen[~seen.clip_id.map(truth.track).isin(excl)]
    print(f"[seen] {len(seen)} seen-circuit clips to refine", flush=True)
    C = {}
    for _, r in seen.iterrows():
        c = prep_clip(trk[r.track], r, a.yaw_dir, r.clip_id, a.gain)
        if c is not None:
            C[r.clip_id] = (r.track, c)
    n_l = sum(np.isfinite(c["a_l"]) for _, c in C.values())
    print(f"[seen] prepared {len(C)} clips ({n_l} with learned speed)", flush=True)

    def build(sy, sr, sl):
        return pd.DataFrame([make_row(trk[t], t, cid, c["D"], *choose(c, sy, sr, sl)) for cid, (t, c) in C.items()])[SUB_COLS]

    if a.mode == "eval":
        ids = list(C)
        tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
        tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
        tps = {c: true_path_points(tel.get_group(c), truth.loc[c, "duration_s"]) for c in ids}
        lengths = {t: v["L"] for t, v in trk.items()}
        base = pred.set_index("clip_id").loc[ids].reset_index()[SUB_COLS]
        res = []

        def ev(name, df):
            sc = score_predictions(df.set_index("clip_id"), truth.loc[ids], lengths, tps)
            ok = sc[sc.track_ok]
            res.append(dict(config=name, score=sc.score.mean(), start_med=ok.e_start_m.median(), start_mean=ok.e_start_m.mean(),
                            span_med=ok.e_span_m.median(), span_mean=ok.e_span_m.mean(), path_med=100 * ok.e_path.median(),
                            s_start=ok.s_start.mean(), s_span=ok.s_span.mean(), s_path=ok.s_path.mean()))
        ev("retrieval (as is)", base)
        grid = list(itertools.product([INF, 4.0, 8.0, 16.0], [8.0, 15.0, 30.0], [INF, 0.04, 0.08]))
        for k, (sy, sr, sl) in enumerate(grid, 1):
            ev(json.dumps({"sy": sy, "sr": sr, "sl": sl}), build(sy, sr, sl))
            if k % 6 == 0:
                print(f"[seen] evaluated {k}/{len(grid)} configs", flush=True)
        R = pd.DataFrame(res).sort_values("score", ascending=False)
        pd.set_option("display.width", 250)
        print(R.head(12).round(3).to_string(index=False))
        print(R[R.config == "retrieval (as is)"].round(3).to_string(index=False, header=False))
        best = R.iloc[0].config
        cfg = json.loads(best) if best.startswith("{") else {"sy": INF, "sr": 1e-3, "sl": INF}
        json.dump(cfg, open(a.out.replace(".csv", "_config.json"), "w"))
        print(f"[seen] best config: {cfg}")
    else:
        cfg = json.load(open(a.config))
        ref = build(float(cfg["sy"]), float(cfg["sr"]), float(cfg["sl"])).set_index("clip_id")
        out = pred.set_index("clip_id")
        out.loc[ref.index, SUB_COLS[1:]] = ref[SUB_COLS[1:]].values
        out = out.reset_index()[SUB_COLS]
        sample = pd.read_csv(f"{a.data_dir}/sample_submission.csv")
        out = out.set_index("clip_id").loc[sample.clip_id.astype(str)].reset_index()
        check_submission(out, sample.clip_id.astype(str).tolist())
        out.to_csv(a.out, index=False, encoding="utf-8")
        print(f"[seen] refined {len(ref)} seen rows with {cfg} -> {a.out}")


if __name__ == "__main__":
    main()
