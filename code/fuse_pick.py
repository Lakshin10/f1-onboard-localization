"""N-way fusion of unseen-branch row sets (different yaw models / settings) and a gated pick.

fuse_n(sets): per clip, among the sets that put the clip on the same circuit as the first (primary) set, take the
medoid start (min summed distance); sets within --thr m of it are 'included'. If >= 2 are included the output is
their mean (start, end, path points) - or, with how=medoid, the medoid set's row; otherwise the primary row.

eval: --sets name=sim_rows[:test_rows],...  --combos "a+b,a+b+c,..."  -> scores every combo x {mean, medoid} on the
      simulation, prints the table, writes --pick json for the best combo if it beats --ref_w by --gain and no circuit
      drops more than --max_drop below the --ref_rows set's per-circuit scores.
test: --pick json -> fuses the test rows of the picked combo into --out.
"""
import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd

from f1common import SUB_COLS, nfc, score_predictions, true_path_points

NUM = [c for c in SUB_COLS if c not in ("clip_id", "track")]


def fuse_n(dfs, L, thr=50.0, how="mean"):
    base = dfs[0].set_index("clip_id")[SUB_COLS[1:]]
    ids = base.index
    D = [d.set_index("clip_id")[SUB_COLS[1:]].reindex(ids) for d in dfs]
    tr = base.track.map(nfc).to_numpy()
    Lv = np.array([L.get(t, np.nan) for t in tr], float)
    S = np.stack([d.fraction_start.to_numpy(float) * Lv for d in D], 1)                    # (n_clips, n_sets)
    same = np.stack([(d.track.map(lambda x: nfc(x) if isinstance(x, str) else "")).to_numpy() == tr for d in D], 1)
    S = np.where(same, S, np.nan)
    diff = np.abs(S[:, :, None] - S[:, None, :])
    cost = np.where(np.isnan(diff), 1e9, diff).sum(2); cost[~same] = np.inf
    med = cost.argmin(1)
    ms = S[np.arange(len(S)), med]
    inc = same & (np.abs(S - ms[:, None]) <= thr)
    X = np.stack([d[NUM].to_numpy(float) for d in D], 1)                                    # (n_clips, n_sets, n_num)
    out = base.copy()
    n_inc = inc.sum(1); use = n_inc >= 2
    if how == "mean":
        Xm = np.nansum(X * inc[:, :, None], 1) / np.maximum(n_inc, 1)[:, None]
    else:
        Xm = X[np.arange(len(X)), med]
    vals = base[NUM].to_numpy(float).copy(); vals[use] = Xm[use]
    out[NUM] = vals
    return out.reset_index()[SUB_COLS], use.mean()


def truth_tables(ids, data_dir):
    tr = pd.read_csv(f"{data_dir}/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc)
    ids = sorted(set(ids) & set(tr.clip_id))
    truth = tr.set_index("clip_id").loc[ids]
    tel = pd.read_csv(f"{data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
    tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
    tps = {c: true_path_points(tel.get_group(c), truth.loc[c, "duration_s"]) for c in ids}
    return ids, truth, tps


def score(df, ids, truth, tps, L, w, H):
    sc = score_predictions(df.set_index("clip_id").loc[ids], truth, L, tps)
    ww = w.reindex(sc.index).fillna(0).to_numpy() if w is not None else np.ones(len(sc))
    tt = truth.track.reindex(sc.index).to_numpy()
    r = dict(score=sc.score.mean(), score_w=np.average(sc.score, weights=ww), gt100=((sc.e_start_m > 100) & sc.track_ok).mean(),
             s_start=sc.s_start[sc.track_ok].mean(), s_span=sc.s_span[sc.track_ok].mean(), s_path=sc.s_path[sc.track_ok].mean())
    for t in H:
        r["sc_" + t[5:9]] = sc.score[tt == t].mean()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "test"], required=True)
    ap.add_argument("--sets", default="", help="name=sim_rows[:test_rows],...")
    ap.add_argument("--combos", default="")
    ap.add_argument("--thr", type=float, default=50.0)
    ap.add_argument("--priors", required=True)
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--weights", default="../feats/w_ho.csv")
    ap.add_argument("--tracks", default="2025_hungarian,2025_canadian,2025_austrian")
    ap.add_argument("--ref_rows", default="", help="name of the reference row set or combo (current best)")
    ap.add_argument("--gain", type=float, default=0.002)
    ap.add_argument("--max_drop", type=float, default=0.005)
    ap.add_argument("--pick", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    pri = pickle.load(open(a.priors, "rb")); L = {nfc(t): r["geom"].L for t, r in pri["tracks"].items()}
    if a.mode == "test":
        p = json.load(open(a.pick))
        dfs = [pd.read_csv(f, encoding="utf-8") for f in p["test_rows"]]
        f, frac = fuse_n(dfs, L, p["thr"], p["how"]) if len(dfs) > 1 else (dfs[0][SUB_COLS], 0.0)
        f.to_csv(a.out, index=False, encoding="utf-8")
        print(f"[fuse_pick] test {p['combo']} ({p['how']}): {len(f)} rows, fused {frac*100:.1f}% -> {a.out}")
        return
    sets = {}
    for kv in [x for x in a.sets.split(",") if x]:
        n, v = kv.split("="); sim, test = (v.split(":") + [None])[:2]
        sets[n] = dict(sim=pd.read_csv(sim, encoding="utf-8"), test=test)
    H = [nfc(t) for t in a.tracks.split(",")]
    ids, truth, tps = truth_tables(set.intersection(*[set(s["sim"].clip_id) for s in sets.values()]), a.data_dir)
    w = pd.read_csv(a.weights).set_index("clip_id").w if os.path.exists(a.weights) else None
    rows, store = [], {}
    for n, s in sets.items():
        rows.append(dict(run=n, fused=0.0, **score(s["sim"], ids, truth, tps, L, w, H))); store[n] = ([n], "single")
    for c in [x for x in a.combos.split(",") if x]:
        names = c.split("+")
        for how in ("mean", "medoid"):
            f, frac = fuse_n([sets[n]["sim"] for n in names], L, a.thr, how)
            run = f"{c}:{how}"; store[run] = (names, how)
            rows.append(dict(run=run, fused=frac, **score(f, ids, truth, tps, L, w, H)))
    T = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(f"[fuse_pick] {len(ids)} simulation clips")
    print(T.round(4).sort_values("score_w", ascending=False).to_string(index=False))
    ref = T[T.run == a.ref_rows].iloc[0]
    sc_cols = [c for c in T.columns if c.startswith("sc_")]
    T["wdrop"] = T.apply(lambda r: max(ref[c] - r[c] for c in sc_cols), axis=1)
    ok = T[(T.score_w >= ref.score_w + a.gain) & (T["wdrop"] <= a.max_drop)]
    print(f"[fuse_pick] reference {a.ref_rows}: {ref.score_w:.4f}; candidates passing (+{a.gain} weighted, worst circuit drop <= {a.max_drop}): {len(ok)}")
    if len(ok):
        b = ok.sort_values("score_w").iloc[-1]; names, how = store[b.run]
        tr = [sets[n]["test"] for n in names]
        json.dump(dict(go=True, combo=b.run, how=how, thr=a.thr, names=names, test_rows=tr, score_w=float(b.score_w),
                       ref_w=float(ref.score_w)), open(a.pick, "w"), indent=1)
        print(f"[fuse_pick] PICK {b.run}: {b.score_w:.4f} ({b.score_w - ref.score_w:+.4f}), worst circuit {-b['wdrop']:+.4f}; test rows {tr}")
    else:
        json.dump(dict(go=False, ref_w=float(ref.score_w)), open(a.pick, "w"))
        print("[fuse_pick] no combo passed")


if __name__ == "__main__":
    main()
