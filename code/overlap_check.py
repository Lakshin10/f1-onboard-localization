"""How often does a clip overlap ANOTHER clip of the SAME LAP (same source video, different cut point)?

If two training clips cover the same stretch of the same lap, their telemetry speed is identical where they overlap
(different laps differ by metres per second). A test clip with a same-lap training clip could be placed by exact
frame matching (frame time -> telemetry track_fraction), i.e. to ~1 m - which is what a 0.94 score needs.
Here, from the labels alone: for every training clip, the other training clips on its circuit whose lap-fraction
ranges overlap by >= --min_overlap s worth of track, and whether the speeds match (same lap) or not.
Reports per circuit: share of clips with a same-lap partner outside their own shared-end group, and how much of the
clip such partners cover; also for the grouped validation clips vs the bank (what our validation can see).
"""
import argparse
import multiprocessing as mp

import numpy as np
import pandas as pd

from f1common import nfc

TEL = None


def work(args):
    t, g = args
    g = g.sort_values("fraction_start").reset_index(drop=True)
    ids = g.clip_id.to_numpy(); fs = g.fraction_start.to_numpy(); fe = g.fraction_end.to_numpy()
    res = []
    for i in range(len(g)):
        A = TEL.get(ids[i])
        if A is None:
            continue
        cov = np.zeros(len(A[0]), bool); n_same = 0
        cand = np.where((fs < fe[i]) & (fe > fs[i]))[0]
        for j in cand:
            if j == i or abs(fe[i] - fe[j]) < 1e-6:
                continue                                    # self, or same shared-end group
            lo = max(fs[i], fs[j]); hi = min(fe[i], fe[j])
            if hi - lo < 0.01 * (fe[i] - fs[i]):
                continue
            B = TEL.get(ids[j])
            if B is None:
                continue
            m = (A[0] >= lo) & (A[0] <= hi)
            if m.sum() < 5:
                continue
            dv = np.abs(A[1][m] - np.interp(A[0][m], B[0], B[1]))
            if np.median(dv) < 0.5 and dv.max() < 2.0:
                n_same += 1; cov |= m
        res.append(dict(clip_id=ids[i], track=t, n_same_lap=n_same, coverage=cov.mean(),
                        start_cov=bool(cov[:3].any()), end_cov=bool(cov[-3:].any())))
    return res


def main():
    global TEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--val_ids", default="../data/val_grp_ids.txt")
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    tr = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc)
    tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "speed_mps", "track_fraction"])
    tel = tel.iloc[::5]                                     # 10 Hz is plenty
    TEL = {c: (g.track_fraction.to_numpy(), g.speed_mps.to_numpy()) for c, g in tel.groupby("clip_id")}
    with mp.get_context("fork").Pool(a.workers) as p:      # Python 3.14 defaults to forkserver (globals not inherited)
        out = sum(p.map(work, list(tr.groupby("track")), chunksize=1), [])
    R = pd.DataFrame(out)
    R["has"] = R.n_same_lap > 0
    per = R.groupby("track").agg(clips=("clip_id", "size"), with_same_lap=("has", "mean"), mean_partners=("n_same_lap", "mean"),
                                 coverage=("coverage", "mean"), start_cov=("start_cov", "mean"), end_cov=("end_cov", "mean"))
    per.index = per.index.str[5:]
    pd.set_option("display.width", 200)
    print("==== training clips with a SAME-LAP overlapping training clip (outside their shared-end group) ====")
    print(per.round(3).to_string())
    print(f"all: {R.has.mean()*100:.1f}% of clips have a same-lap partner; mean coverage {R.coverage.mean()*100:.1f}% of the clip; "
          f"start covered {R.start_cov.mean()*100:.1f}%, end covered {R.end_cov.mean()*100:.1f}%")
    val = set(l.strip() for l in open(a.val_ids) if l.strip())
    print(f"grouped-validation clips: {R[R.clip_id.isin(val)].has.mean()*100:.1f}% have a same-lap partner (any train clip); "
          f"other clips: {R[~R.clip_id.isin(val)].has.mean()*100:.1f}%")
    R.to_csv("../feats/overlap_same_lap.csv", index=False)


if __name__ == "__main__":
    main()
