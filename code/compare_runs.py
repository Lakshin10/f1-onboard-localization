"""Compare candidate submissions on the SAME validation clips with the Kaggle metric.

Every candidate = (seen-circuit retrieval run) + (held-out pipeline run). For each
validation clip the test-time logic is replayed: vote share < threshold -> the
held-out row (if the held-out pipeline produced one), else the retrieval row.
Clips are scored, then split by TRUE circuit:
  seen      : the 20 circuits with training clips
  held-out  : hungarian / canadian / austrian (simulated unseen circuits)
  estimate  = 0.674 * seen + 0.326 * held-out   (test mix: ~32.6% of test clips are unknown)
Paired bootstrap gives a 95% interval for each candidate's gain over the baseline.
Also prints the oracle positioning grids, the sequence-model table and the
full-circuit simulation when those outputs exist.

  python compare_runs.py --feats ../feats --data_dir ../data --baseline v7
"""
import argparse
import glob
import json
import os
import pickle

import numpy as np
import pandas as pd

from f1common import SUB_COLS, nfc, score_predictions, true_path_points

H = {"2025_hungarian", "2025_canadian", "2025_austrian"}
W_SEEN, W_HO = 0.674, 0.326

SEEN_RUNS = {  # name -> (eval prediction csv, diag csv with share, thr json)
    "vote": ("ret_cpu3_val.csv", "ret_cpu3_val_diag.csv", "ret_cpu3_val_thr.json"),
    "joint": ("ret_joint_val.csv", "ret_joint_val_diag.csv", "ret_joint_val_thr.json"),
}
HO_RUNS = {  # name -> held-out cluster prediction csv (eval mode)
    "v7": "ho7val_cluster.csv",
    "v8": "ho8val_cluster.csv",
    "v9": "ho_v9val_cluster.csv",
    "v10": "ho_v10val_cluster.csv",
}
# which (seen, held-out) pair each submission file is
SUBMISSIONS = {("vote", "v7"): "sub_v7_ho12.csv", ("vote", "v8"): "sub_v8.csv", ("vote", "v9"): "sub_v9.csv",
               ("joint", "v7"): "sub_v10s.csv", ("joint", "v10"): "sub_v10.csv"}


def boot_ci(d_seen, d_ho, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for i in range(n):
        a = d_seen[rng.integers(0, len(d_seen), len(d_seen))].mean() if len(d_seen) else 0.0
        b = d_ho[rng.integers(0, len(d_ho), len(d_ho))].mean() if len(d_ho) else 0.0
        out[i] = W_SEEN * a + W_HO * b
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="../feats")
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--subs", default="../subs")
    ap.add_argument("--priors", default="../feats/priors_val.pkl")
    ap.add_argument("--baseline", default="vote+v7")
    a = ap.parse_args()
    F = lambda f: os.path.join(a.feats, f)
    pd.set_option("display.width", 250)

    # ---------------- truth (cached) ----------------
    train = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8")
    train["track"] = train.track.map(nfc)
    val = [l.strip() for l in open(f"{a.data_dir}/val_ids.txt") if l.strip()]
    truth = train.set_index("clip_id").loc[val]
    pri = pickle.load(open(a.priors, "rb"))
    lengths = {t: r["geom"].L for t, r in pri["tracks"].items()}
    cache = F("val_truth_paths.pkl")
    if os.path.exists(cache):
        tps = pickle.load(open(cache, "rb"))
    else:
        print("[cmp] reading telemetry for the validation clips (cached afterwards) ...", flush=True)
        tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
        tel = tel[tel.clip_id.isin(set(val))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
        tps = {c: true_path_points(tel.get_group(c), truth.loc[c, "duration_s"]) for c in val}
        pickle.dump(tps, open(cache, "wb"))
    is_ho = truth.track.isin(H).to_numpy()
    print(f"[cmp] {len(val)} validation clips: {(~is_ho).sum()} seen-circuit, {is_ho.sum()} simulated held-out")

    # ---------------- build + score every available combination ----------------
    seen = {}
    for n, (p, d, t) in SEEN_RUNS.items():
        if all(os.path.exists(F(x)) for x in (p, d, t)):
            seen[n] = (pd.read_csv(F(p), encoding="utf-8").set_index("clip_id"),
                       pd.read_csv(F(d), encoding="utf-8").set_index("clip_id")["share"],
                       json.load(open(F(t)))["share"])
    ho = {n: pd.read_csv(F(f), encoding="utf-8").set_index("clip_id") for n, f in HO_RUNS.items() if os.path.exists(F(f))}
    print(f"[cmp] seen runs found: {list(seen)}   held-out runs found: {list(ho)}")
    scores = {}
    for sn, (sp, share, thr) in seen.items():
        for hn, hp in ho.items():
            pred = sp.reindex(val)[SUB_COLS[1:]].copy()
            unk = share.reindex(val) < thr
            use = unk & pred.index.isin(hp.index)
            pred.loc[use[use].index, SUB_COLS[1:]] = hp.loc[use[use].index, SUB_COLS[1:]].values
            sc = score_predictions(pred, truth, lengths, tps).reindex(val)
            sc["ho"] = is_ho
            scores[f"{sn}+{hn}"] = sc

    def summary(sc):
        s, h = sc[~sc.ho], sc[sc.ho]
        ok_s, ok_h = s[s.track_ok], h[h.track_ok]
        return dict(estimate=W_SEEN * s.score.mean() + W_HO * h.score.mean(),
                    seen=s.score.mean(), heldout=h.score.mean(),
                    ho_track_acc=h.track_ok.mean(),
                    seen_start_med=ok_s.e_start_m.median(), seen_start_mean=ok_s.e_start_m.mean(),
                    seen_span_med=ok_s.e_span_m.median(), seen_span_mean=ok_s.e_span_m.mean(),
                    seen_s_span=ok_s.s_span.mean(),
                    ho_start_med=ok_h.e_start_m.median(), ho_start_mean=ok_h.e_start_m.mean(),
                    ho_start_gt100=(ok_h.e_start_m > 100).mean(),
                    ho_span_med=ok_h.e_span_m.median(), ho_s_span=ok_h.s_span.mean(), ho_s_path=ok_h.s_path.mean())

    if scores:
        base = a.baseline if a.baseline in scores else next(iter(scores))
        rows = []
        for k, sc in scores.items():
            r = dict(candidate=k, **summary(sc))
            b = scores[base]
            d_s = (sc.score - b.score)[~sc.ho].to_numpy(); d_h = (sc.score - b.score)[sc.ho].to_numpy()
            r["gain_vs_base"] = W_SEEN * d_s.mean() + W_HO * d_h.mean()
            lo, hi = boot_ci(d_s, d_h) if k != base else (0.0, 0.0)
            r["gain_95ci"] = f"[{lo:+.4f}, {hi:+.4f}]"
            sn, hn = k.split("+")
            f = SUBMISSIONS.get((sn, hn))
            r["submission"] = (f if os.path.exists(os.path.join(a.subs, f)) else f + " (missing)") if f else "(build it)"
            rows.append(r)
        t = pd.DataFrame(rows).sort_values("estimate", ascending=False)
        print(f"\n==================== CANDIDATES on validation (baseline {base} = public 0.8216) ====================")
        print("estimate = 0.674*seen + 0.326*held-out; gain_95ci = paired bootstrap; a gain whose interval excludes 0 is real")
        main_cols = ["candidate", "estimate", "gain_vs_base", "gain_95ci", "seen", "heldout", "submission"]
        print(t[main_cols].round(4).to_string(index=False))
        print("\n---- details: seen circuits (right-circuit clips) ----")
        print(t[["candidate", "seen", "seen_start_med", "seen_start_mean", "seen_span_med", "seen_span_mean",
                 "seen_s_span"]].round(3).to_string(index=False))
        print("\n---- details: simulated held-out circuits ----")
        print(t[["candidate", "heldout", "ho_track_acc", "ho_start_med", "ho_start_mean", "ho_start_gt100",
                 "ho_span_med", "ho_s_span", "ho_s_path"]].round(3).to_string(index=False))
        best = t.iloc[0]
        print(f"\n>>> best on validation: {best.candidate}  estimate {best.estimate:.4f}  "
              f"({best.gain_vs_base:+.4f} vs {base}, 95% {best.gain_95ci})  -> {best.submission}")
        print(f">>> expected public ~ {0.8216 + best.gain_vs_base:.4f} (public baseline 0.8216 + local gain)")
        if best.submission == "(build it)" or "missing" in best.submission:
            sn, hn = best.candidate.split("+")
            print(f">>> build it: retrieve.py --mode test ... --end_mode <from {SEEN_RUNS[sn][2]}> "
                  f"--fallback_csv ../subs/sub_heldout_cluster_{hn}.csv")
        print("note: held-out has only ~150 validation clips, so held-out gains below ~0.01 are within noise;"
              " the oracle grids below (1500 clips) are the steadier signal for the held-out matcher.")

    # ---------------- oracle positioning grids (held-out matcher, 1500 clips) ----------------
    for tag in ("v8", "v9", "v10"):
        files = sorted(glob.glob(F(f"{tag}grid/*_scores.csv")))
        if not files:
            continue
        rows = []
        for f in files:
            sc = pd.read_csv(f)
            hh = sc[sc.track.isin(H)]
            rows.append(dict(config=os.path.basename(f)[:-len("_scores.csv")], all=sc.score.mean(), ho3=hh.score.mean(),
                             start_med=sc.e_start_m.median(), start_mean=sc.e_start_m.mean(),
                             start_gt100=(sc.e_start_m > 100).mean(), span_med=sc.e_span_m.median(),
                             s_span=sc.s_span.mean(), s_path=sc.s_path.mean()))
        g = pd.DataFrame(rows)
        g["select"] = 0.5 * (g["all"] + g.ho3)
        print(f"\n---- {tag}: oracle positioning grid (true circuit given, lap-sim profiles, 1500 clips) ----")
        print(g.sort_values("select", ascending=False).round(3).to_string(index=False))

    # ---------------- sequence model ----------------
    sj = F("yaw_seq/_seq_summary.json")
    if os.path.exists(sj):
        s = json.load(open(sj))
        print(f"\n---- sequence model: best config {s['config']} (epoch {s['epoch']}) vs HGB ctx12 "
              f"(heading rms med 7.54 all / 10.55 held-out; distance error 6.6% / 10.7%) ----")
        v = pd.DataFrame(s["val"])
        print(v[[c for c in ["group", "n", "corr", "gain", "head_rms_med", "head_rms_p90", "speed_mae",
                             "dist_err_med", "dist_rel_med"] if c in v]].round(3).to_string(index=False))

    # ---------------- full-circuit simulation ----------------
    for f in sorted(glob.glob(F("fs*_cluster_scores.csv"))):
        sc = pd.read_csv(f)
        ok = sc[sc.track_ok]
        hh = sc[sc.track.isin(H)]
        print(f"\n---- full-circuit simulation {os.path.basename(f)}: {len(sc)} unknown clips "
              f"({len(hh)} truly held-out) ----")
        print(f"score {sc.score.mean():.4f} (held-out clips only {hh.score.mean():.4f}), track acc "
              f"{hh.track_ok.mean():.3f}, start median {ok.e_start_m.median():.1f} m / mean {ok.e_start_m.mean():.1f} m, "
              f">100 m {100*(ok.e_start_m > 100).mean():.1f}%, span median {ok.e_span_m.median():.1f} m")
        print(hh.groupby("track").agg(n=("score", "size"), acc=("track_ok", "mean"), score=("score", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
