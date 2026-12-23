"""Span and path from the sequence model's learned speed.

The 1-D CNN (learn_seq.py) gets the distance travelled in a clip to ~1.5-2%
(~10 m on a 10 s clip). Rows from retrieval (seen circuits) or the held-out
matcher keep their START; the span becomes

    span = w * D_speed + (1 - w) * span_row        (D_speed = integral of learned speed)

and, with --path speed, the 6 path points are placed along the lap by the
learned speed's own cumulative-distance curve (instead of the circuit's
average speed profile), scaled to that span.

eval: grid over w x path mode on a prediction csv of training clips, scored
with the Kaggle metric; best -> <out>_best.json.
test: apply configs to a submission; rows of clips listed in --heldout_csv use
the held-out config, the others the seen config.

  python speed_span.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl \
      --pred ../feats/ret_joint_val.csv --yaw_dir ../feats/yaw_seq --out ../feats/ss_seen.csv
  python speed_span.py --mode test --priors ../feats/priors_full.pkl --pred ../subs/sub_v11.csv \
      --yaw_dir ../feats/yaw_seq --seen_cfg ../feats/ss_seen_best.json --heldout_cfg ../feats/ss_ho_best.json \
      --heldout_csv ../subs/sub_heldout_cluster_v11.csv --out ../subs/sub_v13.csv
"""
import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd

from f1common import PATH_FRACS, SUB_COLS, nfc, score_predictions, true_path_points


def speed_curve(yaw_dir, cid):
    f = os.path.join(yaw_dir, cid + ".npz")
    if not os.path.exists(f):
        return None
    d = np.load(f)
    if "speed" not in d.files:
        return None
    t = d["t"].astype(float)
    v = np.maximum(d["speed"].astype(float), 5.0)
    n = min(len(v), len(t) - 1)
    if n < 3:
        return None
    t, v = t[: n + 1], v[:n]
    dur = (int(d["n_raw_frames"]) - 1) / float(d["native_fps"])
    tt = np.concatenate([[0.0], t[1:] - t[0]])
    cum = np.concatenate([[0.0], np.cumsum(v * np.diff(t))])
    # extend to [0, dur] at the edge speeds
    if tt[-1] < dur:
        tt = np.append(tt, dur); cum = np.append(cum, cum[-1] + v[-1] * (dur - tt[-2]))
    return tt, cum, dur


def apply(row, g, L, sc, w, path_mode):
    s0 = row.fraction_start * L
    span_row = max((row.fraction_end - row.fraction_start) * L, 0.0)
    tt, cum, dur = sc
    D = float(np.interp(dur, tt, cum))
    span = w * D + (1 - w) * span_row
    se = min(s0 + span, L)
    out = row.copy()
    out["fraction_end"] = float(g.s_to_frac(se))
    if path_mode == "speed" and D > 1:
        sp = s0 + (se - s0) * np.interp(PATH_FRACS * dur, tt, cum) / D
        px, py = g.xy_at(np.minimum(sp, L))
        for i in range(6):
            out[f"x{i+1}"] = float(px[i]); out[f"y{i+1}"] = float(py[i])
    return out


def transform(pred, geo, yaw_dir, w, path_mode, curves):
    rows = []
    for _, r in pred.iterrows():
        t = nfc(r.track)
        sc = curves.get(r.clip_id)
        if sc is None or t not in geo:
            rows.append(r); continue
        g = geo[t]
        rows.append(apply(r, g, g.L, sc, w, path_mode))
    return pd.DataFrame(rows)[SUB_COLS] if rows else pd.DataFrame(columns=SUB_COLS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "test"], required=True)
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--priors", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--yaw_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--seen_cfg", default=None)
    ap.add_argument("--heldout_cfg", default=None)
    ap.add_argument("--heldout_csv", default=None)
    ap.add_argument("--weights", default=None, help="clip_id,w (shift_check.py); also report the test-weighted score")
    a = ap.parse_args()
    pri = pickle.load(open(a.priors, "rb"))
    geo = {t: r["geom"] for t, r in pri["tracks"].items()}
    pred = pd.read_csv(a.pred, encoding="utf-8")
    pred["track"] = pred.track.map(nfc)
    curves = {}
    for k, c in enumerate(pred.clip_id):
        sc = speed_curve(a.yaw_dir, c)
        if sc is not None:
            curves[c] = sc
        if (k + 1) % 2000 == 0:
            print(f"[ss] speed curves {k+1}/{len(pred)}", flush=True)
    print(f"[ss] {len(curves)}/{len(pred)} clips have learned speed", flush=True)

    if a.mode == "test":
        ho = set(pd.read_csv(a.heldout_csv).clip_id) if a.heldout_csv else set()
        cs = json.load(open(a.seen_cfg)) if a.seen_cfg else dict(w=0.0, path="profile")
        ch = json.load(open(a.heldout_cfg)) if a.heldout_cfg else dict(w=0.0, path="profile")
        print(f"[ss] seen config {cs}  held-out config {ch}  ({len(ho)} held-out rows)")
        p1 = transform(pred[~pred.clip_id.isin(ho)], geo, a.yaw_dir, cs["w"], cs["path"], curves)
        p2 = transform(pred[pred.clip_id.isin(ho)], geo, a.yaw_dir, ch["w"], ch["path"], curves)
        out = pd.concat([p1, p2]).set_index("clip_id").loc[pred.clip_id].reset_index()
        out.to_csv(a.out, index=False, encoding="utf-8")
        print(f"[ss] wrote {len(out)} rows -> {a.out}")
        return

    train = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8")
    train["track"] = train.track.map(nfc)
    ids = pred.clip_id.tolist()
    truth = train.set_index("clip_id").loc[ids]
    lengths = {t: g.L for t, g in geo.items()}
    tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
    tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
    tps = {c: true_path_points(tel.get_group(c), truth.loc[c, "duration_s"]) for c in ids}
    tab = []
    for path_mode in ("profile", "speed"):
        for w in (0.0, 0.25, 0.5, 0.75, 1.0):
            p = transform(pred, geo, a.yaw_dir, w, path_mode, curves)
            sc = score_predictions(p.set_index("clip_id"), truth, lengths, tps)
            ok = sc[sc.track_ok]
            wscore = np.nan
            if a.weights:
                ww = pd.read_csv(a.weights).set_index("clip_id").w.reindex(sc.index).fillna(0).to_numpy()
                wscore = float(np.average(sc.score.to_numpy(), weights=ww)) if ww.sum() > 0 else np.nan
            tab.append(dict(path=path_mode, w=w, score=sc.score.mean(), score_w=wscore, span_med=ok.e_span_m.median(),
                            span_mean=ok.e_span_m.mean(), span_gt60=(ok.e_span_m > 60).mean(),
                            s_span=ok.s_span.mean(), path_med=ok.e_path.median(), s_path=ok.s_path.mean()))
    t = pd.DataFrame(tab)
    pd.set_option("display.width", 200)
    print(f"\n==== span/path from learned speed: {a.label} ({len(ids)} clips; w=0 & profile = input) ====")
    print(t.round(4).to_string(index=False))
    key = "score_w" if a.weights else "score"
    b = t.iloc[int(np.argmax(t[key].to_numpy()))]
    base = float(t[(t.w == 0) & (t.path == "profile")][key].iloc[0])
    cfg = dict(w=float(b.w), path=b.path, score=float(b[key]), input_score=base, metric=key)
    json.dump(cfg, open(a.out.replace(".csv", "_best.json"), "w"))
    print(f"[ss] best {a.label}: w {b.w}  path {b.path}  {key} {b[key]:.4f} (input {base:.4f}, {b[key]-base:+.4f})")


if __name__ == "__main__":
    main()
