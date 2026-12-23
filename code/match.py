"""Baseline matcher: observed heading curve vs every (track, start, speed scale).

For a hypothesis (track c, start arc length s0, speed scale a) the car is at
s(t) with  T_c(s(t)) = T_c(s0) + a*t,  where T_c is the cumulative lap time
from the track's speed profile (empirical from telemetry for seen tracks, lap
simulation for held-out ones). The predicted heading change psi_c(s(t)) -
psi_c(s0) is compared with the heading integrated from video yaw.

  track      : argmax_c  [ log prior_c + log mean_h exp(-cost_h) ]
               cost = mse_heading / 2 sigma^2  (+ mse_logspeed / 2 sigma_v^2 with --sigma_v:
               learned per-step speed vs alpha * v_c(s(t)); this pins the position along
               straights and braking zones, where the heading curve is flat)
  start/end  : best hypothesis on that track (refined), as map fractions
  path       : map x,y at s(t) for t = 25..75% of the clip

Modes:
  eval : clips from train (ids file) -> local score with the Kaggle metric,
         also fits the yaw gain and writes it to --calib_out
  test : all clips in sample_submission.csv -> submission csv
"""
import argparse
import json
import os
import pickle
import time
import multiprocessing as mp

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from f1common import (PATH_FRACS, SUB_COLS, TRACK_IDS, check_submission, nfc,
                      score_predictions, summarize_scores, true_path_points)

G = {}  # globals shared with forked workers


def setup_tracks(priors, force_sim):
    tr = {}
    for t in TRACK_IDS:
        if t not in priors["tracks"]:
            continue
        rec = priors["tracks"][t]
        g = rec["geom"]
        use_sim = rec["v_emp"] is None or t in force_sim
        v = rec["v_sim"] if use_sim else rec["v_emp"]
        v = np.maximum(v, 5.0)
        T = np.concatenate([[0.0], np.cumsum(np.diff(g.s) / (0.5 * (v[1:] + v[:-1])))])
        tr[t] = dict(g=g, s=g.s, T=T, psi=np.degrees(g.psi), L=g.L, sim=use_sim, logv=np.log(v))
    counts = priors["counts"]
    seen = [c for t, c in counts.items() if t in tr and not tr[t]["sim"]]
    mean_c = float(np.mean(seen)) if seen else 1.0
    pri = {t: (counts.get(t, mean_c) if not tr[t]["sim"] else mean_c) for t in tr}
    z = sum(pri.values())
    return tr, {t: np.log(c / z) for t, c in pri.items()}


def load_heading(cid):
    a = G["args"]
    f = os.path.join(a.yaw_dir, cid + ".npz")
    if not os.path.exists(f):
        return None
    d = np.load(f)
    t = d["t"]
    if len(t) < 3 or len(d["yaw"]) == 0:
        return None
    yaw = d["yaw"].astype(float).copy()
    ok = d["ok"].astype(bool)
    if ok.sum() < 3:
        return None
    if (~ok).any():  # interpolate yaw *rate* over failed steps
        mid = 0.5 * (t[1:] + t[:-1])
        rate = yaw / np.diff(t)
        rate[~ok] = np.interp(mid[~ok], mid[ok], rate[ok])
        yaw = rate * np.diff(t)
    h = np.concatenate([[0.0], np.cumsum(yaw * G["gain"])])
    dur = (int(d["n_raw_frames"]) - 1) / float(d["native_fps"])
    spd = None
    if "speed" in d.files and len(d["speed"]) == len(yaw):
        spd = (0.5 * (t[1:] + t[:-1]), np.maximum(d["speed"].astype(float), 5.0))
    return t, h, dur, spd


def hyp_errors(trk, tau, hobs, s0, alphas, lvobs=None):
    """cost for all s0 x alphas (heading mse / 2 sigma^2 [+ log-speed term]); inf where
    the clip would cross s/f. Also returns the heading mse and the positions."""
    T, s, psi = trk["T"], trk["s"], trk["psi"]
    T0 = np.interp(s0, s, T)
    psi0 = np.interp(s0, s, psi)
    tgt = T0[:, None, None] + alphas[None, :, None] * tau[None, None, :]
    valid = tgt[:, :, -1] <= T[-1]
    st = np.interp(tgt.ravel(), T, s).reshape(tgt.shape)
    pr = np.interp(st.ravel(), s, psi).reshape(tgt.shape) - psi0[:, None, None]
    r = hobs[None, None, :] - pr
    if G["args"].fit_drift:
        # remove the best linear-in-time drift from the residual
        tt = tau - tau.mean()
        b = (r * tt).sum(-1) / max((tt ** 2).sum(), 1e-9)
        r = r - b[..., None] * tt
    mse = (r ** 2).mean(-1)
    mse[~valid] = np.inf
    cc = G["args"].cauchy_c
    if cc > 0:  # heavy-tailed heading loss: ~r^2 for small residuals, ~log for outliers
        rob = (cc ** 2 * np.log1p((r / cc) ** 2)).mean(-1)
        rob[~valid] = np.inf
        cost = rob / (2 * G["args"].sigma ** 2)
    else:
        cost = mse / (2 * G["args"].sigma ** 2)
    if lvobs is not None and G["args"].sigma_v > 0:
        lvp = np.interp(st.ravel(), s, trk["logv"]).reshape(tgt.shape) + np.log(alphas)[None, :, None]
        rv = np.clip(lvobs[None, None, :] - lvp, -0.5, 0.5)
        cost = cost + (rv ** 2).mean(-1) / (2 * G["args"].sigma_v ** 2)
    return cost, mse, st


def match_clip(cid):
    a = G["args"]
    loaded = load_heading(cid)
    if loaded is None:
        return cid, None
    t, h, dur, spd = loaded
    tau = np.append(np.arange(0, dur, a.dt), dur)
    hobs = np.interp(tau, t, h)
    lvobs = np.log(np.interp(tau, spd[0], spd[1])) if (spd is not None and a.sigma_v > 0) else None
    res = {}
    tracks = G["tracks"]
    if G.get("oracle") is not None:  # eval only: positioning quality given the true circuit
        tracks = {G["oracle"][cid]: tracks[G["oracle"][cid]]}
    for name, trk in tracks.items():
        lo, hi, n = (a.alpha_sim if trk["sim"] else a.alpha_emp)
        alphas = np.linspace(lo, hi, int(n))
        s0 = np.arange(0, trk["L"], a.step_m)
        cost, mse, _ = hyp_errors(trk, tau, hobs, s0, alphas, lvobs)
        fin = np.isfinite(cost)
        if not fin.any():
            continue
        score = logsumexp(-cost[fin]) - np.log(fin.sum()) + (G["logprior"][name] if a.use_prior else 0.0)
        i, j = np.unravel_index(np.argmin(np.where(fin, cost, np.inf)), cost.shape)
        res[name] = dict(score=score, s0=s0[i], alpha=alphas[j], mse=mse[i, j])
    if not res:
        return cid, None
    ranked = sorted(res, key=lambda k: -res[k]["score"])
    best = ranked[0]
    trk = G["tracks"][best]
    b = res[best]
    if a.mbr_tau > 0:
        return cid, mbr_decode(cid, trk, best, res, ranked, tau, hobs, lvobs, dur)
    # local refinement
    s0f = np.clip(np.arange(b["s0"] - 3 * a.step_m, b["s0"] + 3 * a.step_m, 0.25), 0, trk["L"] - 1)
    lo, hi, n = (a.alpha_sim if trk["sim"] else a.alpha_emp)
    da = (hi - lo) / max(n - 1, 1)
    alf = np.linspace(b["alpha"] - da, b["alpha"] + da, 9)
    cost, mse, st = hyp_errors(trk, tau, hobs, s0f, alf, lvobs)
    i, j = np.unravel_index(np.argmin(cost), cost.shape)
    s_start = s0f[i]
    T = trk["T"]
    t0 = np.interp(s_start, trk["s"], T)
    s_end = np.interp(min(t0 + alf[j] * dur, T[-1]), T, trk["s"])
    s_path = np.interp(t0 + alf[j] * PATH_FRACS * dur, T, trk["s"])
    g = trk["g"]
    px, py = g.xy_at(s_path)
    out = dict(track=best, score=float(res[best]["score"]), fraction_start=float(g.s_to_frac(s_start)),
               fraction_end=float(g.s_to_frac(s_end)), px=px, py=py,
               rmse_deg=float(np.sqrt(mse[i, j])), alpha=float(alf[j]),
               margin=float(res[best]["score"] - res[ranked[1]]["score"]) if len(ranked) > 1 else 99.0,
               second=ranked[1] if len(ranked) > 1 else "",
               turn_deg=float(np.abs(np.diff(hobs)).sum()), dur=dur)
    return cid, out


def tri_smooth(p, half, step, circular=True):
    """convolve a density on a grid (spacing step) with a triangle of half-width half."""
    k = max(int(round(half / step)), 1)
    ker = 1.0 - np.abs(np.arange(-k, k + 1)) / (k + 1)
    if circular:
        pp = np.concatenate([p[-k:], p, p[:k]])
        return np.convolve(pp, ker, mode="same")[k:-k]
    return np.convolve(p, ker, mode="same")


def mbr_decode(cid, trk, best, res, ranked, tau, hobs, lvobs, dur):
    """Minimum-Bayes-risk outputs on the chosen circuit: posterior over the
    (s0, alpha) grid with temperature --mbr_tau, start = peak of the marginal
    smoothed with the 100 m s_start triangle, span = peak of the span
    distribution smoothed with the 60 m s_span triangle; alpha is then the one
    whose span at that start is closest."""
    a = G["args"]
    lo, hi, n = (a.alpha_sim if trk["sim"] else a.alpha_emp)
    alphas = np.linspace(lo, hi, int(n))
    s0 = np.arange(0, trk["L"], a.step_m)
    cost, mse, st = hyp_errors(trk, tau, hobs, s0, alphas, lvobs)
    fin = np.isfinite(cost)
    w = np.where(fin, np.exp(-(cost - cost[fin].min()) / a.mbr_tau), 0.0)
    w /= w.sum()
    p0 = w.sum(1)
    i = int(np.argmax(tri_smooth(p0, 100.0, a.step_m)))
    span = st[:, :, -1] - s0[:, None]
    sb = np.arange(0, max(span[fin].max(), 10.0) + a.step_m, a.step_m)
    hs = np.bincount(np.clip((span[fin] / a.step_m).round().astype(int), 0, len(sb) - 1),
                     weights=w[fin], minlength=len(sb))
    d = sb[int(np.argmax(tri_smooth(hs, 60.0, a.step_m, circular=False)))]
    s_start = s0[i]
    T, s = trk["T"], trk["s"]
    t0 = np.interp(s_start, s, T)
    af = np.linspace(lo, hi, 4 * int(n))
    spans = np.interp(np.minimum(t0 + af * dur, T[-1]), T, s) - s_start
    alf = af[int(np.argmin(np.abs(spans - d)))]
    s_end = np.interp(min(t0 + alf * dur, T[-1]), T, s)
    s_path = np.interp(t0 + alf * PATH_FRACS * dur, T, s)
    g = trk["g"]
    px, py = g.xy_at(s_path)
    j = int(np.argmin(np.abs(alphas - alf)))
    return dict(track=best, score=float(res[best]["score"]), fraction_start=float(g.s_to_frac(s_start)),
                fraction_end=float(g.s_to_frac(s_end)), px=px, py=py,
                rmse_deg=float(np.sqrt(mse[i, j])) if np.isfinite(mse[i, j]) else -1.0, alpha=float(alf),
                margin=float(res[best]["score"] - res[ranked[1]]["score"]) if len(ranked) > 1 else 99.0,
                second=ranked[1] if len(ranked) > 1 else "",
                turn_deg=float(np.abs(np.diff(hobs)).sum()), dur=dur,
                p_start100=float(p0[np.abs((s0 - s_start + trk["L"] / 2) % trk["L"] - trk["L"] / 2) < 100].sum()))


def to_rows(results, fallback_track):
    rows, diag = [], []
    for cid, o in results:
        if o is None:
            row = dict(clip_id=cid, track=fallback_track, fraction_start=0.4, fraction_end=0.45)
            for k in range(6):
                row[f"x{k+1}"] = 10.0 * k; row[f"y{k+1}"] = 0.0
            diag.append(dict(clip_id=cid, status="fallback"))
        else:
            row = dict(clip_id=cid, track=o["track"], fraction_start=o["fraction_start"],
                       fraction_end=o["fraction_end"])
            for k in range(6):
                row[f"x{k+1}"] = o["px"][k]; row[f"y{k+1}"] = o["py"][k]
            diag.append(dict(clip_id=cid, status="ok", **{k: v for k, v in o.items() if k not in ("px", "py")}))
        rows.append(row)
    return pd.DataFrame(rows)[SUB_COLS], pd.DataFrame(diag)


def run_pool(ids):
    a = G["args"]
    results = []
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(match_clip, ids, chunksize=4), 1):
            results.append(r)
            if k % 200 == 0 or k == len(ids):
                el = time.time() - t0
                print(f"[match] {k}/{len(ids)} ({100*k/len(ids):.1f}%)  elapsed {el/60:.1f} min  "
                      f"ETA {el/k*(len(ids)-k)/60:.1f} min", flush=True)
    return results


def fit_gain(ids, tel):
    """Least-squares gain between integrated video yaw and telemetry heading."""
    num = den = 0.0
    errs = []
    for cid in ids:
        G["gain"] = 1.0
        lh = load_heading(cid)
        if lh is None or cid not in tel.groups:
            continue
        t, h = lh[0], lh[1]
        tc = tel.get_group(cid)
        ht = np.interp(t, tc.t_s.to_numpy(), tc.heading_deg.to_numpy())
        num += (h * ht).sum(); den += (h * h).sum()
        errs.append((h, ht))
    gain = num / max(den, 1e-9)
    end_err = [abs(gain * h[-1] - ht[-1]) for h, ht in errs]
    rms = [np.sqrt(np.mean((gain * h - ht) ** 2)) for h, ht in errs]
    print(f"[calib] clips={len(errs)}  gain={gain:.4f} (sign {'OK' if gain > 0 else 'FLIPPED'})  "
          f"heading rms per clip: median {np.median(rms):.2f} deg  end-of-clip error median "
          f"{np.median(end_err):.2f} deg, 90th pct {np.percentile(end_err, 90):.2f} deg")
    return gain


def parse_range(s):
    lo, hi, n = s.split(",")
    return float(lo), float(hi), int(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "test"], required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--priors", required=True)
    ap.add_argument("--yaw_dir", required=True)
    ap.add_argument("--ids", default=None, help="eval: txt of train clip ids")
    ap.add_argument("--out", required=True, help="csv of predictions / submission")
    ap.add_argument("--calib_out", default="calib.json")
    ap.add_argument("--calib", default=None, help="test: json with the fitted gain")
    ap.add_argument("--gain", type=float, default=None, help="override yaw gain")
    ap.add_argument("--force_sim", default="", help="comma list: use lap-sim speed for these tracks")
    ap.add_argument("--restrict_tracks", default="", help="comma list: only consider these circuits")
    ap.add_argument("--sigma", type=float, default=3.0, help="heading noise (deg) in the likelihood")
    ap.add_argument("--sigma_v", type=float, default=0.0,
                    help="log-speed noise for the learned-speed term (0 = off, as in v4-v7)")
    ap.add_argument("--cauchy_c", type=float, default=0.0,
                    help="> 0: Cauchy heading loss with scale c degrees (robust to yaw outliers); 0 = squared error")
    ap.add_argument("--mbr_tau", type=float, default=0.0,
                    help="> 0: minimum-Bayes-risk start/span with posterior temperature tau (0 = best match, as v4-v8)")
    ap.add_argument("--track_csv", default=None,
                    help="csv with clip_id,track: match each clip only against that circuit (e.g. the retrieval prediction)")
    ap.add_argument("--oracle_track", action="store_true",
                    help="eval: only the true circuit (measures positioning alone)")
    ap.add_argument("--dt", type=float, default=0.2)
    ap.add_argument("--step_m", type=float, default=2.0)
    ap.add_argument("--alpha_emp", default="0.94,1.06,9")
    ap.add_argument("--alpha_sim", default="0.82,1.18,19")
    ap.add_argument("--fit_drift", action="store_true")
    ap.add_argument("--no_prior", dest="use_prior", action="store_false")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    a.alpha_emp = parse_range(a.alpha_emp)
    a.alpha_sim = parse_range(a.alpha_sim)
    G["args"] = a

    with open(a.priors, "rb") as f:
        priors = pickle.load(f)
    force_sim = set(nfc(t) for t in a.force_sim.split(",") if t) | set(priors.get("holdout", []))
    if a.force_sim == "all":
        force_sim = set(priors["tracks"])
    G["tracks"], G["logprior"] = setup_tracks(priors, force_sim)
    restrict = [nfc(t) for t in a.restrict_tracks.split(",") if t]
    if restrict:
        G["tracks"] = {t: v for t, v in G["tracks"].items() if t in restrict}
        lp = {t: G["logprior"][t] for t in G["tracks"]}
        z = np.log(sum(np.exp(v) for v in lp.values()))
        G["logprior"] = {t: v - z for t, v in lp.items()}
    print(f"[match] tracks: {len(G['tracks'])}; lap-sim speed for: "
          f"{sorted(t for t, v in G['tracks'].items() if v['sim'])}")
    fallback = max(G["logprior"], key=G["logprior"].get)

    if a.mode == "eval":
        train = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8")
        train["track"] = train.track.map(nfc)
        ids = [l.strip() for l in open(a.ids) if l.strip()]
        ids = [i for i in ids if os.path.exists(os.path.join(a.yaw_dir, i + ".npz"))]
        if a.limit:
            ids = ids[:a.limit]
        print(f"[eval] {len(ids)} clips with yaw features; reading telemetry ...", flush=True)
        tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv",
                          usecols=["clip_id", "t_s", "x_m", "y_m", "heading_deg"])
        tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
        gain = a.gain if a.gain is not None else fit_gain(ids, tel)
        json.dump({"gain": gain}, open(a.calib_out, "w"))
        G["gain"] = gain
        if a.oracle_track:
            G["oracle"] = train.set_index("clip_id").loc[ids].track.to_dict()
        if a.track_csv:
            tc = pd.read_csv(a.track_csv, encoding="utf-8"); tc["track"] = tc.track.map(nfc)
            tc = tc[tc.track.isin(G["tracks"])]
            G["oracle"] = dict(zip(tc.clip_id, tc.track)); ids = [i for i in ids if i in G["oracle"]]
        print(f"[eval] gain {gain:.4f}  sigma {a.sigma}  sigma_v {a.sigma_v}  oracle {a.oracle_track}", flush=True)
        results = run_pool(ids)
        pred, diag = to_rows(results, fallback)
        pred.to_csv(a.out, index=False, encoding="utf-8")
        diag.to_csv(a.out.replace(".csv", "_diag.csv"), index=False, encoding="utf-8")
        truth = train.set_index("clip_id").loc[ids]
        lengths = {t: rec["geom"].L for t, rec in priors["tracks"].items()}
        tps = {cid: true_path_points(tel.get_group(cid), truth.loc[cid, "duration_s"]) for cid in ids}
        sc = score_predictions(pred.set_index("clip_id"), truth, lengths, tps)
        sc.to_csv(a.out.replace(".csv", "_scores.csv"), encoding="utf-8")
        summarize_scores(sc, "all eval clips")
        sim = [t for t, v in G["tracks"].items() if v["sim"]]
        if sim and sc.track.isin(sim).any():
            summarize_scores(sc[sc.track.isin(sim)], "lap-sim (simulated unseen) tracks")
            summarize_scores(sc[~sc.track.isin(sim)], "seen tracks")
    else:
        sample = pd.read_csv(f"{a.data_dir}/sample_submission.csv")
        ids = sample.clip_id.astype(str).tolist()
        if a.ids:
            keep = set(l.strip() for l in open(a.ids) if l.strip())
            ids = [i for i in ids if i in keep]
        if a.limit:
            ids = ids[:a.limit]
        gain = a.gain if a.gain is not None else json.load(open(a.calib))["gain"] if a.calib else 1.0
        G["gain"] = gain
        if a.track_csv:
            tc = pd.read_csv(a.track_csv, encoding="utf-8"); tc["track"] = tc.track.map(nfc)
            tc = tc[tc.track.isin(G["tracks"])]
            G["oracle"] = dict(zip(tc.clip_id, tc.track)); ids = [i for i in ids if i in G["oracle"]]
        print(f"[test] {len(ids)} clips, yaw gain {gain:.4f}", flush=True)
        results = run_pool(ids)
        sub, diag = to_rows(results, fallback)
        sub = sub.set_index("clip_id").loc[ids].reset_index()
        sub.to_csv(a.out, index=False, encoding="utf-8")
        diag.to_csv(a.out.replace(".csv", "_diag.csv"), index=False, encoding="utf-8")
        print(f"[test] fallback rows: {(diag.status == 'fallback').sum()}")
        print(f"[test] predicted track counts:\n{sub.track.value_counts().to_string()}")
        if not a.limit and not a.ids and not a.track_csv:
            check_submission(sub, sample.clip_id.astype(str).tolist())
        print(f"[done] wrote {a.out}")


if __name__ == "__main__":
    main()
