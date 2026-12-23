"""Score / fuse unseen-branch row files.

eval: per-circuit table (score, weighted score, track acc, start > 100 m, components) for several row files on the
      leave-3-circuits-out simulation, plus FUSED rows of pairs A+B: where both put a clip on the same circuit within
      --thr m, start / end / path points are averaged; elsewhere A is kept.
fuse: write fused rows of --a and --b (test).
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd

from f1common import SUB_COLS, nfc, score_predictions, true_path_points


def fuse(A, B, L, thr=50.0):
    A = A.set_index("clip_id"); B = B.set_index("clip_id").reindex(A.index)
    same = (A.track.map(nfc) == B.track.map(nfc)).to_numpy()
    Lv = A.track.map(lambda t: L.get(nfc(t), np.nan)).to_numpy(float)
    d = np.abs(A.fraction_start.to_numpy() - B.fraction_start.to_numpy()) * Lv
    m = same & (d <= thr)
    out = A.copy()
    num = [c for c in SUB_COLS if c not in ("clip_id", "track")]
    out.loc[m, num] = 0.5 * (A.loc[m, num].to_numpy(float) + B.loc[m, num].to_numpy(float))
    return out.reset_index(), m.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "fuse"], default="eval")
    ap.add_argument("--rows", default="", help="name=path,...")
    ap.add_argument("--pairs", default="", help="nameA+nameB,... fused and scored")
    ap.add_argument("--thr", type=float, default=50.0)
    ap.add_argument("--priors", required=True)
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--weights", default="../feats/w_ho.csv")
    ap.add_argument("--tracks", default="2025_hungarian,2025_canadian,2025_austrian")
    ap.add_argument("--a"); ap.add_argument("--b"); ap.add_argument("--out")
    ap.add_argument("--table_out", default=None)
    a = ap.parse_args()
    pri = pickle.load(open(a.priors, "rb")); L = {nfc(t): r["geom"].L for t, r in pri["tracks"].items()}
    if a.mode == "fuse":
        f, frac = fuse(pd.read_csv(a.a, encoding="utf-8"), pd.read_csv(a.b, encoding="utf-8"), L, a.thr)
        f[SUB_COLS].to_csv(a.out, index=False, encoding="utf-8")
        print(f"[fuse] {len(f)} rows, averaged {frac*100:.1f}% -> {a.out}")
        return
    R = {kv.split("=")[0]: pd.read_csv(kv.split("=")[1], encoding="utf-8") for kv in a.rows.split(",") if kv}
    for p in [x for x in a.pairs.split(",") if x]:
        x, y = p.split("+"); R[p], frac = fuse(R[x], R[y], L, a.thr)
        print(f"[fuse] {p}: averaged {frac*100:.1f}% of clips")
    tr = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc)
    H = [nfc(t) for t in a.tracks.split(",")]
    ids = sorted(set.intersection(*[set(r.clip_id) for r in R.values()]) & set(tr.clip_id))
    truth = tr.set_index("clip_id").loc[ids]
    tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
    tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
    tps = {c: true_path_points(tel.get_group(c), truth.loc[c, "duration_s"]) for c in ids}
    w = pd.read_csv(a.weights).set_index("clip_id").w if os.path.exists(a.weights) else None
    rows = []
    for n, df in R.items():
        sc = score_predictions(df.set_index("clip_id").loc[ids], truth, L, tps)
        ww = w.reindex(sc.index).fillna(0).to_numpy() if w is not None else np.ones(len(sc))
        tt = truth.track.reindex(sc.index).to_numpy()
        row = dict(run=n, score=sc.score.mean(), score_w=np.average(sc.score, weights=ww), track_acc=sc.track_ok.mean(),
                   gt100=((sc.e_start_m > 100) & sc.track_ok).mean(), s_start=sc.s_start[sc.track_ok].mean(),
                   s_span=sc.s_span[sc.track_ok].mean(), s_path=sc.s_path[sc.track_ok].mean())
        for t in H:
            m = tt == t
            row["sc_" + t[5:9]] = sc.score[m].mean(); row["acc_" + t[5:9]] = sc.track_ok[m].mean()
        rows.append(row)
    pd.set_option("display.width", 250)
    print(f"[rows_eval] {len(ids)} clips common to all row files")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    if a.table_out:
        pd.DataFrame(rows).to_csv(a.table_out, index=False)


if __name__ == "__main__":
    main()
