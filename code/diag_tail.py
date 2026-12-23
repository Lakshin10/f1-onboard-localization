"""Where is the score lost? Tail rates and loss decomposition from *_scores.csv files.

  python diag_tail.py --label seen --scores ../feats/ret_cpu3_val_scores.csv
  python diag_tail.py --label heldout --ok_only \
      --scores "../feats/ho7val_2025_*_scores.csv" --diag "../feats/ho7val_2025_*_diag.csv"

--ok_only keeps only rows with the right circuit (use it for match.py files run
with --restrict_tracks: each clip is scored once per circuit, and only the row of
its true circuit says anything about positioning). With --diag the rows are also
binned by match confidence (margin / p_start100) and by how much the clip turns
(turn_deg: low = mostly straight).
"""
import argparse
import glob

import numpy as np
import pandas as pd

W = dict(start=0.25, span=0.15, path=0.50)


def read(spec):
    files = []
    for part in spec.split(","):
        files += sorted(glob.glob(part))
    return pd.concat([pd.read_csv(f, encoding="utf-8") for f in files], ignore_index=True), files


def table(sc, by=None):
    def agg(d):
        ok = d.track_ok
        return pd.Series(dict(
            n=len(d), score=d.score.mean(), track_acc=ok.mean(),
            start_gt100=(d.e_start_m[ok] > 100).mean(), span_gt60=(d.e_span_m[ok] > 60).mean(),
            path_gt20=(d.e_path[ok] > 0.2).mean(),
            start_med=d.e_start_m[ok].median(), start_mean=d.e_start_m[ok].mean(),
            span_med=d.e_span_m[ok].median(), span_mean=d.e_span_m[ok].mean()))
    if by is None:
        return agg(sc).to_frame().T
    return sc.groupby(by, observed=True).apply(agg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, help="csv / comma list / glob of *_scores.csv")
    ap.add_argument("--diag", default="", help="matching *_diag.csv files (optional)")
    ap.add_argument("--ok_only", action="store_true")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    sc, files = read(a.scores)
    print(f"==== {a.label}: {len(files)} file(s), {len(sc)} rows ====")
    if a.ok_only:
        sc = sc[sc.track_ok].drop_duplicates("clip_id")
        print(f"[tail] kept {len(sc)} rows with the right circuit")
    ok = sc.track_ok
    loss = pd.Series({
        "wrong circuit": (~ok).mean() * 1.0,
        "start (0.25)": (ok * W["start"] * (1 - sc.s_start)).mean(),
        "span  (0.15)": (ok * W["span"] * (1 - sc.s_span)).mean(),
        "path  (0.50)": (ok * W["path"] * (1 - sc.s_path)).mean()})
    print(f"mean score {sc.score.mean():.4f}; score lost per clip by component (sums to {loss.sum():.4f}):")
    print(loss.round(4).to_string())
    o = sc[ok]
    tail = o.e_start_m > 100
    print(f"\nclips with start error > 100 m: {100*tail.mean():.1f}%  -> they lose "
          f"{(W['start'] * (1 - o.s_start[tail])).sum() / len(sc):.4f} (start) + "
          f"{(W['path'] * (1 - o.s_path[tail])).sum() / len(sc):.4f} (path) per clip on average")
    print(f"clips with span error > 60 m : {100*(o.e_span_m > 60).mean():.1f}%")
    print(f"start error quantiles (m): " + "  ".join(f"p{int(q*100)} {o.e_start_m.quantile(q):.0f}"
                                                   for q in (.5, .75, .9, .95, .99)))
    print(f"span  error quantiles (m): " + "  ".join(f"p{int(q*100)} {o.e_span_m.quantile(q):.0f}"
                                                   for q in (.5, .75, .9, .95, .99)))
    print("\nper circuit:")
    print(table(sc, "track").round(3).to_string())

    if a.diag:
        dg, _ = read(a.diag)
        dg = dg[dg.get("status", "ok") == "ok"] if "status" in dg else dg
        if "track" in dg:  # restricted runs: one diag row per (clip, circuit) -> the true circuit's row
            dg = dg.merge(sc[["clip_id", "track"]].rename(columns={"track": "true_track"}), on="clip_id")
            dg = dg[dg.track == dg.true_track]
        m = sc.merge(dg.drop(columns=[c for c in ("track", "score") if c in dg]), on="clip_id", how="inner")
        for col, q in (("turn_deg", 4), ("margin", 4), ("p_start100", 4), ("rmse_deg", 4)):
            if col in m and m[col].notna().sum() > 20:
                m[col + "_bin"] = pd.qcut(m[col].rank(method="first"), q, labels=[f"q{i+1}" for i in range(q)])
                print(f"\nbinned by {col} (q1 = lowest):")
                t = table(m, col + "_bin")
                t[col + "_mean"] = m.groupby(col + "_bin", observed=True)[col].mean()
                if col == "p_start100":
                    t["calibration: P(start<100m) predicted vs actual"] = \
                        m.groupby(col + "_bin", observed=True)[col].mean().round(2).astype(str) + " vs " + \
                        (1 - t.start_gt100).round(2).astype(str)
                print(t.round(3).to_string())


if __name__ == "__main__":
    main()
