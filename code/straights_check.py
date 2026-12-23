"""Are we failing on straights or in corners?

For every scored validation clip, the TRUE lap segment it covers is looked up on the
map and classified by how much it turns (sum of |heading change| from start to end):
  straight  < 30 deg      mixed  30-120 deg      corners  > 120 deg
plus where the clip ends (on a straight / in a corner). Score components, tail rates
and the share of the total loss per class are printed for each scores file given.

  python straights_check.py --priors ../feats/priors_full.pkl \
     --scores seen_ft:../feats/ret_grp_ft_val_scores.csv,heldout:../feats/fsR15_cluster_scores.csv
"""
import argparse
import pickle

import numpy as np
import pandas as pd

from f1common import nfc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--priors", default="../feats/priors_full.pkl")
    ap.add_argument("--scores", required=True, help="label:path,label:path (score_predictions output csv)")
    a = ap.parse_args()
    pri = pickle.load(open(a.priors, "rb"))
    tr = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc)
    tr = tr.set_index("clip_id")
    geo = {t: r["geom"] for t, r in pri["tracks"].items()}

    def seg(cid):
        r = tr.loc[cid]; g = geo[r.track]
        s0, s1 = g.frac_to_s(r.fraction_start), g.frac_to_s(r.fraction_end)
        if s1 < s0:
            s1 += g.L
        ss = np.arange(s0, s1, 2.0) % g.L
        psi = np.degrees(np.interp(ss, g.s, g.psi))
        turn = float(np.abs(np.diff(np.unwrap(np.radians(psi)))).sum() * 180 / np.pi) if len(ss) > 1 else 0.0
        kap = np.abs(np.interp(ss, g.s, g.kappa))
        return turn, float((kap < 1 / 400).mean()), float(abs(np.interp(s0 % g.L, g.s, g.kappa)) < 1 / 400)

    pd.set_option("display.width", 220)
    for spec in a.scores.split(","):
        lab, f = spec.split(":", 1)
        sc = pd.read_csv(f).set_index("clip_id")
        sc = sc[sc.index.isin(tr.index)]
        info = pd.DataFrame([seg(c) for c in sc.index], index=sc.index, columns=["turn_deg", "straight_frac", "start_on_straight"])
        d = sc.join(info)
        d["class"] = pd.cut(d.turn_deg, [-1, 30, 120, 1e9], labels=["straight <30deg", "mixed 30-120", "corners >120"])
        ok = d.track_ok
        d["loss"] = 1 - d.score
        tot = d.loss.sum()
        g = d.groupby("class", observed=True)
        t = pd.DataFrame(dict(
            n=g.size(), share_of_clips=g.size() / len(d), score=g.score.mean(),
            s_start=g.apply(lambda x: x.s_start[x.track_ok].mean()), s_span=g.apply(lambda x: x.s_span[x.track_ok].mean()),
            s_path=g.apply(lambda x: x.s_path[x.track_ok].mean()), track_acc=g.track_ok.mean(),
            start_gt100=g.apply(lambda x: (x.e_start_m[x.track_ok] > 100).mean()),
            span_err_med=g.apply(lambda x: x.e_span_m[x.track_ok].median()),
            share_of_loss=g.loss.sum() / tot))
        print(f"\n==== {lab}: {len(d)} clips, mean score {d.score.mean():.4f} ====")
        print(t.round(3).to_string())
        st = d[ok].groupby(d[ok].start_on_straight > 0.5)
        print("by where the clip STARTS:  " + "   ".join(
            f"{'on a straight' if k else 'in a corner'}: n {len(x)}  s_start {x.s_start.mean():.3f}  start>100m {(x.e_start_m > 100).mean():.3f}"
            for k, x in st))


if __name__ == "__main__":
    main()
