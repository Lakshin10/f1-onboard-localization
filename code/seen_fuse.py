"""Seen circuits: fall back to yaw/speed map matching where retrieval is weak.

Test clips on seen circuits look less like the training bank than our validation
clips do (shift_check.py: top-1 similarity lower, AUC 0.78). Where retrieval is
weak (low conf) and the map matcher (same circuit, empirical speed profile,
ensemble yaw + speed) is confident (p_start100) and disagrees by > d metres, take
the matcher's row. The rule is tuned on validation re-weighted to look like test.

eval:  python seen_fuse.py --mode eval --ret ../feats/ret_joint_ss_val.csv --ret_diag ../feats/ret_joint_val_diag.csv \
          --match ../feats/sm_val.csv --weights ../feats/w_seen.csv --data_dir ../data --priors ../feats/priors_val.pkl \
          --out ../feats/fuse_val.csv
test:  python seen_fuse.py --mode test --ret ../subs/sub_v16b.csv --ret_diag ../subs/sub_v10s_diag.csv \
          --match ../feats/sm_test.csv --config ../feats/fuse_val_best.json --out ../subs/sub_v18.csv
"""
import argparse
import json
import pickle

import numpy as np
import pandas as pd

from f1common import SUB_COLS, nfc, score_predictions, true_path_points


def fuse(ret, rd, mt, md, L, c, d, p):
    r = ret.set_index("clip_id").copy()
    m = mt.set_index("clip_id")
    j = rd.join(md[["p_start100"]], how="inner").join(m[["fraction_start"]], how="inner")
    j = j.join(r[["track", "fraction_start"]], rsuffix="_r", how="inner")
    j["track"] = j.track_r.map(nfc) if "track_r" in j else j.track
    Ls = j.track.map(L).astype(float)
    dist = (j.fraction_start - j.fraction_start_r).abs() * Ls
    sel = (j.conf < c) & (dist > d) & (j.p_start100 >= p)
    ids = sel[sel].index
    r.loc[ids, SUB_COLS[2:]] = m.loc[ids, SUB_COLS[2:]].values
    return r.reset_index()[SUB_COLS], len(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "test"], required=True)
    ap.add_argument("--ret", required=True)
    ap.add_argument("--ret_diag", required=True)
    ap.add_argument("--match", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--priors", default="../feats/priors_full.pkl")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    pri = pickle.load(open(a.priors, "rb"))
    L = {t: r["geom"].L for t, r in pri["tracks"].items()}
    ret = pd.read_csv(a.ret, encoding="utf-8"); ret["track"] = ret.track.map(nfc)
    rd = pd.read_csv(a.ret_diag).set_index("clip_id")[["conf"]]
    mt = pd.read_csv(a.match, encoding="utf-8")
    md = pd.read_csv(a.match.replace(".csv", "_diag.csv")).set_index("clip_id")
    if "p_start100" not in md:
        md["p_start100"] = 1.0
    if a.mode == "test":
        cfg = json.load(open(a.config))
        out, n = fuse(ret, rd, mt, md, L, cfg["c"], cfg["d"], cfg["p"])
        out.to_csv(a.out, index=False, encoding="utf-8")
        print(f"[fuse] config {cfg}: replaced {n} of {len(out)} rows -> {a.out}")
        return
    tr = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc)
    ids = ret.clip_id.tolist()
    truth = tr.set_index("clip_id").loc[ids]
    tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
    tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
    tps = {c: true_path_points(tel.get_group(c), truth.loc[c, "duration_s"]) for c in ids}
    w = pd.read_csv(a.weights).set_index("clip_id").w if a.weights else None
    rows = []
    for c in (0.0, 0.90, 0.92, 0.94, 0.96, 2.0):
        for d in (50.0, 100.0):
            for p in (0.0, 0.5, 0.8):
                if c == 0.0 and (d, p) != (50.0, 0.0):
                    continue
                out, n = fuse(ret, rd, mt, md, L, c, d, p)
                sc = score_predictions(out.set_index("clip_id"), truth, L, tps)
                sc = sc[sc.index.isin(w.index)] if w is not None else sc
                ww = w.reindex(sc.index).to_numpy() if w is not None else np.ones(len(sc))
                ok = sc.track_ok.to_numpy(bool)
                rows.append(dict(c=c, d=d, p=p, replaced=n, score=sc.score.mean(),
                                 score_w=np.average(sc.score, weights=ww),
                                 start_gt100_w=np.average((sc.e_start_m > 100) & ok, weights=ww),
                                 s_span_w=np.average(sc.s_span, weights=ww)))
    t = pd.DataFrame(rows).sort_values("score_w", ascending=False)
    pd.set_option("display.width", 200)
    print("\n==== seen circuits: retrieval vs map-matcher fallback (c = conf below which a swap is allowed; "
          "c=0 = retrieval only; score_w = weighted to look like test) ====")
    print(t.round(4).to_string(index=False))
    b = t.iloc[0]; base = t[t.c == 0.0].iloc[0]
    cfg = dict(c=float(b.c), d=float(b.d), p=float(b.p), score_w=float(b.score_w), base_w=float(base.score_w))
    json.dump(cfg, open(a.out.replace(".csv", "_best.json"), "w"))
    print(f"[fuse] best {cfg}  ({b.score_w - base.score_w:+.4f} weighted, {b.score - base.score:+.4f} unweighted)")


if __name__ == "__main__":
    main()
