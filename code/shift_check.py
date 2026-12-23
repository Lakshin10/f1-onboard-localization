"""Label-free check: do the test clips look like our validation clips?

Compares the per-clip diagnostics our own pipeline produces (no labels needed) on
validation vs test:
  seen circuits : retrieval stats  conf (top-1 similarity), share (vote share), peak, alpha, n_frames
  held-out      : matcher stats    rmse_deg (heading fit residual), alpha, turn_deg, dur
A logistic classifier test-vs-validation gives the AUC (0.5 = same distribution,
-> 1 = very different) and importance weights w = p(test)/p(val) for every
validation clip; the weighted validation score estimates the test score of the
same method. Run it for any method whose validation scores exist.

  python shift_check.py --feats ../feats --subs ../subs
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from f1common import nfc


def shift(val, test, cols, label):
    X = pd.concat([val[cols], test[cols]]).astype(float)
    X = X.fillna(X.median())
    y = np.r_[np.zeros(len(val)), np.ones(len(test))]
    Xs = StandardScaler().fit_transform(X)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(Xs, y)
    p = clf.predict_proba(Xs)[:, 1]
    auc = roc_auc_score(y, p)
    pv = np.clip(p[: len(val)], 1e-3, 1 - 1e-3)
    w = (pv / (1 - pv)) * (len(val) / len(test))
    w = np.clip(w / w.mean(), 0, 10)
    print(f"\n==== {label}: {len(val)} validation vs {len(test)} test clips; test-vs-val AUC {auc:.3f} "
          f"(0.5 = same distribution); effective val size after weighting {w.sum() ** 2 / (w ** 2).sum():.0f}")
    q = pd.DataFrame({c: [val[c].median(), test[c].median(), val[c].quantile(.1), test[c].quantile(.1),
                          val[c].quantile(.9), test[c].quantile(.9)] for c in cols},
                     index=["val p50", "test p50", "val p10", "test p10", "val p90", "test p90"]).T
    print(q.round(3).to_string())
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="../feats")
    ap.add_argument("--subs", default="../subs")
    ap.add_argument("--val_scores", default="ret_joint_val_scores.csv")
    a = ap.parse_args()
    F = lambda f: os.path.join(a.feats, f)
    H = {"2025_hungarian", "2025_canadian", "2025_austrian"}

    # ---------------- seen circuits ----------------
    vd = pd.read_csv(F("ret_joint_val_diag.csv")).set_index("clip_id")
    td = pd.read_csv(os.path.join(a.subs, "sub_v10s_diag.csv")).set_index("clip_id")
    import json
    thr = json.load(open(F("ret_joint_val_thr.json")))["share"]
    vs = pd.read_csv(F(a.val_scores)).set_index("clip_id")
    vs["true_track"] = vs.track.map(nfc) if "track" in vs else None
    seen_val = vd[(vd.share >= thr)].join(vs[["score", "track_ok", "e_start_m", "e_span_m", "s_start", "s_span", "s_path"]], how="inner")
    seen_val = seen_val[~seen_val.index.isin(vs.index[vs.track.map(nfc).isin(H)])] if "track" in vs else seen_val
    seen_test = td[td.share >= thr]
    cols = [c for c in ["conf", "share", "peak", "alpha", "n_frames"] if c in td and c in vd]
    w = shift(seen_val, seen_test, cols, "SEEN circuits (retrieval statistics)")
    pd.DataFrame({"clip_id": seen_val.index, "w": w}).to_csv(F("w_seen.csv"), index=False)
    sv = seen_val
    for name, ww in (("unweighted", np.ones(len(sv))), ("weighted to test", w)):
        m = lambda c: np.average(sv[c].to_numpy(dtype=float), weights=ww)
        ok = sv.track_ok.to_numpy(bool)
        print(f"[seen] {name:16s} score {m('score'):.4f}  s_start {m('s_start'):.3f}  s_span {m('s_span'):.3f}  "
              f"s_path {m('s_path'):.3f}  start>100m {np.average((sv.e_start_m > 100) & ok, weights=ww):.3f}")

    # ---------------- held-out circuits ----------------
    def ho_diag(pattern, cluster_csv):
        cl = pd.read_csv(cluster_csv)[["clip_id", "track"]]
        cl["track"] = cl.track.map(nfc)
        rows = []
        for f in glob.glob(pattern):
            d = pd.read_csv(f)
            d = d[d.get("status", "ok") == "ok"] if "status" in d else d
            rows.append(d)
        d = pd.concat(rows)
        d["track"] = d.track.map(nfc)
        return d.merge(cl, on=["clip_id", "track"]).set_index("clip_id")
    try:
        fv = ho_diag(F("fs14_2025_*_diag.csv"), F("fs14_cluster.csv"))
        ft = ho_diag(F("ho_v15test_2025_*_diag.csv"), os.path.join(a.subs, "sub_heldout_cluster_v15.csv"))
        cols = [c for c in ["rmse_deg", "alpha", "turn_deg", "dur"] if c in fv and c in ft]
        w = shift(fv, ft, cols, "HELD-OUT circuits (matcher statistics: simulation fs14 vs test)")
        pd.DataFrame({"clip_id": fv.index, "w": w}).to_csv(F("w_ho.csv"), index=False)
        fsc = pd.read_csv(F("fs14_cluster_scores.csv")).set_index("clip_id")
        j = fv.join(fsc[["score", "s_start", "s_span", "s_path", "e_start_m"]], how="inner", rsuffix="_sc")  # noqa
        ww = pd.Series(w, index=fv.index).reindex(j.index).to_numpy()
        for name, wt in (("unweighted", np.ones(len(j))), ("weighted to test", ww)):
            m = lambda c: np.average(j[c].to_numpy(dtype=float), weights=wt)
            print(f"[held-out] {name:16s} score {m('score_sc' if 'score_sc' in j else 'score'):.4f}  "
                  f"s_start {m('s_start'):.3f}  s_span {m('s_span'):.3f}  s_path {m('s_path'):.3f}  "
                  f"start>100m {np.average(j.e_start_m > 100, weights=wt):.3f}")
        print("\nper test circuit (matcher stats):")
        print(ft.groupby("track")[cols].median().round(2).assign(n=ft.groupby("track").size()).to_string())
        print("per simulated circuit:")
        print(fv.groupby("track")[cols].median().round(2).assign(n=fv.groupby("track").size()).to_string())
    except Exception as e:  # noqa
        print(f"[held-out] skipped: {e}")


if __name__ == "__main__":
    main()
