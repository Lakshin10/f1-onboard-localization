"""Learn per-step yaw (and speed) from dense-flow features using telemetry.

Inputs : flowfeat.py extract outputs (one npz per clip: X (steps, F), t)
Targets: heading change per step and speed, from train_telemetry.csv
Models : ridge (standardised) and HistGradientBoosting, compared on the
         validation clips; also raw single-feature estimators with a gain.
Eval   : per-step correlation, gain, integrated heading RMS per clip, split
         into seen circuits and --holdout_tracks (excluded from training to
         mimic the 3 circuits that have no training clips); speed MAE and
         clip-distance error.
Output : <out_dir>/<clip>.npz in extract_yaw.py format (t, yaw, ok,
         n_raw_frames, native_fps) + speed, so match.py can use it directly.
         Validation clips get predictions from the model trained without them;
         test clips from a refit on all training clips.

  python learn_yaw.py --data_dir ../data --feat_train_dir ../feats/flowfeat/train \
     --feat_test_dir ../feats/flowfeat/validation --val_ids ../data/val_ids.txt \
     --holdout_tracks 2025_hungarian,2025_canadian,2025_austrian --out_dir ../feats/yaw_learned
"""
import argparse
import glob
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from f1common import nfc
from flowfeat import GLOBAL_NAMES

NG = len(GLOBAL_NAMES)


def with_context(X, ctx):
    if ctx <= 0:
        return X
    G = X[:, :NG]
    parts = [X]
    for d in range(1, ctx + 1):
        parts.append(np.concatenate([np.repeat(G[:1], d, 0), G[:-d]], 0))
        parts.append(np.concatenate([G[d:], np.repeat(G[-1:], d, 0)], 0))
    return np.concatenate(parts, 1)


def load_feats(d, ids, ctx):
    out = {}
    for cid in ids:
        f = os.path.join(d, cid + ".npz")
        if not os.path.exists(f):
            continue
        z = np.load(f)
        X = np.nan_to_num(z["X"].astype(np.float32))
        if len(X) < 2:
            continue
        out[cid] = dict(X=with_context(X, ctx), t=z["t"], nraw=int(z["n_raw_frames"]), fps=float(z["native_fps"]))
    return out


def heading_metrics(pred_steps, true_steps):
    rms, end = [], []
    for p, y in zip(pred_steps, true_steps):
        hp = np.cumsum(p); hy = np.cumsum(y)
        rms.append(np.sqrt(np.mean((hp - hy) ** 2))); end.append(abs(hp[-1] - hy[-1]))
    P = np.concatenate(pred_steps); Y = np.concatenate(true_steps)
    return dict(corr=np.corrcoef(P, Y)[0, 1], gain=(P @ Y) / max(P @ P, 1e-9),
                head_rms_med=np.median(rms), head_rms_p90=np.percentile(rms, 90), end_err_med=np.median(end))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--feat_train_dir", required=True)
    ap.add_argument("--feat_test_dir", default=None)
    ap.add_argument("--val_ids", required=True)
    ap.add_argument("--holdout_tracks", default="")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ctx", type=int, default=3)
    ap.add_argument("--max_rows", type=int, default=1_000_000)
    ap.add_argument("--hgb_iter", type=int, default=400)
    ap.add_argument("--write_holdout_all", action="store_true",
                    help="also write yaw files for all training clips of --holdout_tracks")
    ap.add_argument("--no_test", action="store_true", help="skip the refit + test-clip files")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    holdout = set(nfc(t) for t in a.holdout_tracks.split(",") if t)

    train = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8")
    train["track"] = train.track.map(nfc)
    c2t = dict(zip(train.clip_id, train.track))
    val_ids = [l.strip() for l in open(a.val_ids) if l.strip()]
    avail = [os.path.basename(f)[:-4] for f in glob.glob(os.path.join(a.feat_train_dir, "*.npz"))]
    avail = [c for c in avail if c in c2t]
    t0 = time.time()
    feats = load_feats(a.feat_train_dir, avail, a.ctx)
    print(f"[learn] loaded {len(feats)} train-clip feature files in {time.time()-t0:.0f}s", flush=True)

    tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "heading_deg", "speed_mps"])
    tel = tel[tel.clip_id.isin(set(feats))].sort_values(["clip_id", "t_s"])
    for cid, tc in tel.groupby("clip_id"):
        r = feats[cid]
        ts = tc.t_s.to_numpy()
        h = np.interp(r["t"], ts, tc.heading_deg.to_numpy())
        mid = 0.5 * (r["t"][1:] + r["t"][:-1])
        r["y"] = np.diff(h)[: len(r["X"])]
        r["v"] = np.interp(mid, ts, tc.speed_mps.to_numpy())[: len(r["X"])]
        r["dt"] = np.diff(r["t"])[: len(r["X"])]
    feats = {c: r for c, r in feats.items() if "y" in r and len(r["y"]) == len(r["X"])}
    vset = set(val_ids)
    tr_ids = [c for c in feats if c not in vset and c2t[c] not in holdout]
    va_ids = [c for c in feats if c in vset]
    print(f"[learn] train clips {len(tr_ids)}, val clips {len(va_ids)} "
          f"({sum(c2t[c] in holdout for c in va_ids)} on held-out circuits)", flush=True)

    def stack(ids, cap):
        X = np.concatenate([feats[c]["X"] for c in ids]); Y = np.concatenate([feats[c]["y"] for c in ids])
        V = np.concatenate([feats[c]["v"] for c in ids])
        if len(X) > cap:
            sel = np.random.default_rng(0).choice(len(X), cap, replace=False)
            X, Y, V = X[sel], Y[sel], V[sel]
        return X, Y, V

    Xtr, Ytr, Vtr = stack(tr_ids, a.max_rows)
    print(f"[learn] training rows {len(Xtr):,}, features {Xtr.shape[1]}", flush=True)

    def fit_models(X, Y, V):
        m = {}
        t1 = time.time()
        m["ridge"] = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X, Y)
        print(f"[learn] ridge fitted ({time.time()-t1:.0f}s)", flush=True)
        t1 = time.time()
        m["hgb"] = HistGradientBoostingRegressor(max_iter=a.hgb_iter, learning_rate=0.08, max_leaf_nodes=63,
                                                 early_stopping=True, validation_fraction=0.1,
                                                 n_iter_no_change=25, random_state=0).fit(X, Y)
        print(f"[learn] hgb yaw fitted, {m['hgb'].n_iter_} iters ({time.time()-t1:.0f}s)", flush=True)
        t1 = time.time()
        m["speed"] = HistGradientBoostingRegressor(max_iter=a.hgb_iter, learning_rate=0.08, max_leaf_nodes=63,
                                                   early_stopping=True, validation_fraction=0.1,
                                                   n_iter_no_change=25, random_state=0).fit(X, V)
        print(f"[learn] hgb speed fitted, {m['speed'].n_iter_} iters ({time.time()-t1:.0f}s)", flush=True)
        return m

    models = fit_models(Xtr, Ytr, Vtr)

    # ---------------- evaluation on validation clips ----------------
    raw_cols = {n: GLOBAL_NAMES.index(n) for n in ["yaw_rot3", "yaw_flowup", "D_yaw_rot3", "D_yaw_flowup"]}
    gains = {}
    for n, j in raw_cols.items():  # raw estimator gain fitted on training rows
        x = Xtr[:, j]; gains[n] = (x @ Ytr) / max(x @ x, 1e-9)
    groups = {"all": va_ids, "seen": [c for c in va_ids if c2t[c] not in holdout],
              "held-out circuits": [c for c in va_ids if c2t[c] in holdout]}
    # timing check: does the video estimate lead/lag telemetry heading?
    j = raw_cols["D_yaw_rot3"]
    lag_rows = []
    for lag in range(-25, 26):
        xs, ys = [], []
        for c in va_ids:
            x = feats[c]["X"][:, j]; y = feats[c]["y"]
            if lag >= 0:
                xs.append(x[: len(x) - lag] if lag else x); ys.append(y[lag:])
            else:
                xs.append(x[-lag:]); ys.append(y[: len(y) + lag])
        X_, Y_ = np.concatenate(xs), np.concatenate(ys)
        lag_rows.append((lag, np.corrcoef(X_, Y_)[0, 1]))
    bl, bc = max(lag_rows, key=lambda r: r[1])
    c0 = dict(lag_rows)[0]
    dt_med = np.median(np.concatenate([feats[c]["dt"] for c in va_ids]))
    print(f"\n[lag] raw D_yaw_rot3 vs telemetry: corr {c0:.3f} at lag 0, best {bc:.3f} at lag {bl:+d} steps "
          f"({bl*dt_med*1000:+.0f} ms; + = telemetry lags video)")
    print("[lag] " + "  ".join(f"{l:+d}:{c:.3f}" for l, c in lag_rows if l % 5 == 0))
    preds = {}
    for name in ["ridge", "hgb"] + list(raw_cols):
        preds[name] = {}
        for c in va_ids:
            X = feats[c]["X"]
            preds[name][c] = models[name].predict(X) if name in models else gains[name] * X[:, raw_cols[name]]
    rows = []
    for gname, ids in groups.items():
        if not ids:
            continue
        for name in preds:
            m = heading_metrics([preds[name][c] for c in ids], [feats[c]["y"] for c in ids])
            rows.append(dict(group=gname, model=name, n=len(ids), **m))
    res = pd.DataFrame(rows)
    print("\n==== yaw per step vs telemetry (heading in deg) ====")
    print(res.round(3).to_string(index=False))
    best = res[res.group == "all"].sort_values("head_rms_med").iloc[0].model
    print(f"\n[learn] best yaw model on validation: {best}")

    sp = {c: models["speed"].predict(feats[c]["X"]) for c in va_ids}
    for gname, ids in groups.items():
        if not ids:
            continue
        mae = np.mean(np.concatenate([np.abs(sp[c] - feats[c]["v"]) for c in ids]))
        derr = [abs((sp[c] * feats[c]["dt"]).sum() - (feats[c]["v"] * feats[c]["dt"]).sum()) for c in ids]
        drel = [d / max((feats[c]["v"] * feats[c]["dt"]).sum(), 1) for d, c in zip(derr, ids)]
        print(f"[speed] {gname:18s} MAE {mae:5.2f} m/s   clip distance error median {np.median(derr):6.1f} m "
              f"({100*np.median(drel):.1f}%)  90th pct {np.percentile(derr, 90):6.1f} m")

    def write(cid, r, yaw, spd):
        np.savez_compressed(os.path.join(a.out_dir, cid + ".npz"), t=r["t"][: len(yaw) + 1], yaw=yaw,
                            ok=np.ones(len(yaw), bool), n_raw_frames=r["nraw"], native_fps=r["fps"], speed=spd)

    pick = lambda m, X: m[best].predict(X) if best in m else gains[best] * X[:, raw_cols[best]]
    for c in va_ids:
        write(c, feats[c], pick(models, feats[c]["X"]), sp[c])
    print(f"[learn] wrote {len(va_ids)} validation-clip yaw files -> {a.out_dir}", flush=True)
    if a.write_holdout_all and holdout:
        # every training clip of the held-out circuits (never used for fitting) -> full-circuit simulation
        hids = [c for c in feats if c2t[c] in holdout and c not in vset]
        for c in hids:
            write(c, feats[c], pick(models, feats[c]["X"]), models["speed"].predict(feats[c]["X"]))
        print(f"[learn] wrote {len(hids)} extra held-out-circuit clip files (full-circuit simulation)", flush=True)

    if a.feat_test_dir and not a.no_test:
        print("[learn] refitting on all training clips for the test set ...", flush=True)
        all_ids = list(feats)
        Xa, Ya, Va = stack(all_ids, a.max_rows)
        models_all = fit_models(Xa, Ya, Va)
        if best not in models_all:
            x = Xa[:, raw_cols[best]]; gains[best] = (x @ Ya) / max(x @ x, 1e-9)
        tids = [os.path.basename(f)[:-4] for f in glob.glob(os.path.join(a.feat_test_dir, "*.npz"))]
        n = 0
        for k in range(0, len(tids), 1000):
            tf = load_feats(a.feat_test_dir, tids[k:k + 1000], a.ctx)
            for c, r in tf.items():
                write(c, r, pick(models_all, r["X"]), models_all["speed"].predict(r["X"]))
                n += 1
            print(f"[learn] test {min(k+1000, len(tids))}/{len(tids)}", flush=True)
        print(f"[learn] wrote {n} test-clip yaw files -> {a.out_dir}")


if __name__ == "__main__":
    main()
