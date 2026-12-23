"""Rescale spans with a new learned distance: span_new = span * (1 - w + w * D_new / D_old).

D = learned cumulative distance over the clip (speed_curve). Start and path points stay (the path is scored after a
similarity fit, so its scale does not matter). eval: grouped-validation seen rows and the unseen simulation rows, w
grid. test: --w_seen / --w_unseen on --rows, skipping rows listed in --skip_from (exact rows).
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd

from f1common import SUB_COLS, nfc, score_predictions, true_path_points
from speed_span import speed_curve


def D(yd, c):
    sc = speed_curve(yd, c)
    if sc is None:
        return np.nan
    tt, cum, dur = sc
    return float(np.interp(dur, tt, cum))


def rescale(rows, old, new, w, Lg):
    out = rows.copy(); n = 0
    for c, r in rows.iterrows():
        a, b = D(old, c), D(new, c)
        if not (np.isfinite(a) and np.isfinite(b)) or a < 10:
            continue
        g = Lg.get(nfc(r.track))
        if g is None:
            continue
        s0, s1 = g.frac_to_s(r.fraction_start), g.frac_to_s(r.fraction_end)
        f = 1 - w + w * np.clip(b / a, 0.85, 1.15)
        out.loc[c, "fraction_end"] = float(np.clip(g.s_to_frac(min(s0 + (s1 - s0) * f, g.L)), 0, 1)); n += 1
    return out, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "test"], required=True)
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--priors", default="../feats/priors_full.pkl")
    ap.add_argument("--seen_rows", default="../feats/salign3_val_rows.csv")
    ap.add_argument("--sim_rows", default="../feats/fsV53_sim.csv")
    ap.add_argument("--val_ids", default="../data/val_grp_ids.txt")
    ap.add_argument("--old", default="../feats/yaw_aens")
    ap.add_argument("--new", default="../feats/yaw_tm_aens")
    ap.add_argument("--ws", default="0.25,0.5,0.75,1.0")
    ap.add_argument("--rows", default=None)
    ap.add_argument("--skip_from", default=None)
    ap.add_argument("--w_seen", type=float, default=0.0)
    ap.add_argument("--w_unseen", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--res_out", default="../feats/span_rescale.csv")
    a = ap.parse_args()
    Lg = {nfc(t): r["geom"] for t, r in pickle.load(open(a.priors, "rb"))["tracks"].items()}
    tr = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc)
    H = ["2025_hungarian", "2025_canadian", "2025_austrian"]
    if a.mode == "eval":
        val = set(l.strip() for l in open(a.val_ids) if l.strip())
        res = []
        for name, f, sel in (("seen", a.seen_rows, lambda R: R.index.isin(val) & ~R.track.isin(H)),
                             ("unseen", a.sim_rows, lambda R: R.track.isin(H))):
            R = pd.read_csv(f, encoding="utf-8").set_index("clip_id"); R["track"] = R.track.map(nfc)
            R = R[sel(R) & R.index.isin(set(tr.clip_id))]
            ids = list(R.index); truth = tr.set_index("clip_id").loc[ids]
            tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
            tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
            tps = {c: true_path_points(tel.get_group(c), truth.loc[c, "duration_s"]) for c in ids}
            Ld = {t: g.L for t, g in Lg.items()}
            base = score_predictions(R, truth, Ld, tps); ok = base.track_ok
            # learned-distance error itself
            Dt = {c: (Lg[truth.loc[c, "track"]].frac_to_s(truth.loc[c, "fraction_end"]) - Lg[truth.loc[c, "track"]].frac_to_s(truth.loc[c, "fraction_start"])) for c in ids}
            eo = np.array([abs(D(a.old, c) / Dt[c] - 1) for c in ids if Dt[c] > 50]); en = np.array([abs(D(a.new, c) / Dt[c] - 1) for c in ids if Dt[c] > 50])
            print(f"\n==== {name}: {len(ids)} clips; learned distance rel. error median old {np.nanmedian(eo)*100:.2f}% -> new {np.nanmedian(en)*100:.2f}% "
                  f"(mean {np.nanmean(eo)*100:.2f}% -> {np.nanmean(en)*100:.2f}%) ====")
            print(f"  base: score {base.score.mean():.4f}, span err med {base.e_span_m[ok].median():.1f} m, s_span {base.s_span[ok].mean():.4f}")
            for w in [float(x) for x in a.ws.split(",")]:
                mod, n = rescale(R, a.old, a.new, w, Lg)
                sc = score_predictions(mod, truth, Ld, tps)
                print(f"  w {w:<4g}: {n} rescaled; span err med {sc.e_span_m[ok].median():.1f} m, s_span {sc.s_span[ok].mean():.4f}; score "
                      f"{base.score.mean():.4f} -> {sc.score.mean():.4f} ({sc.score.mean() - base.score.mean():+.4f})")
                res.append(dict(branch=name, w=w, gain=sc.score.mean() - base.score.mean()))
        pd.DataFrame(res).to_csv(a.res_out, index=False)
        return
    S = pd.read_csv(a.rows, encoding="utf-8").set_index("clip_id"); S["track"] = S.track.map(nfc)
    skip = set()
    if a.skip_from:
        p0, p1 = a.skip_from.split(":")
        A0 = pd.read_csv(p0, encoding="utf-8").set_index("clip_id"); A1 = pd.read_csv(p1, encoding="utf-8").set_index("clip_id").reindex(A0.index)
        skip = set(A0.index[(A0.fraction_start - A1.fraction_start).abs() > 1e-9])
    seen_t = set(tr.track)
    out = S.copy()
    for w, sel in ((a.w_seen, S.track.isin(seen_t)), (a.w_unseen, ~S.track.isin(seen_t))):
        if w <= 0:
            continue
        R = S[sel & ~S.index.isin(skip)]
        mod, n = rescale(R, a.old, a.new, w, Lg)
        out.loc[mod.index, "fraction_end"] = mod.fraction_end
        print(f"[span] w {w}: rescaled {n} rows")
    out.reset_index()[SUB_COLS].to_csv(a.out, index=False, encoding="utf-8")
    print(f"[span] -> {a.out}")


if __name__ == "__main__":
    main()
