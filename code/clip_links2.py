"""Exact shared-frame links between clips (from feats/clip_ends.npz written by clip_links.py).

The training labels say clips are cut as windows ENDING at shared cut points: 15195 unique starts but only 12769
unique ends among 15240 clips, i.e. ~2470 clips end on exactly the same frame as another clip (nested windows of one
source video). A test clip whose LAST frame is the same frame as a training clip's last frame shares its source:
  - its fraction_end is that training clip's fraction_end (exact)
  - if the training clip is longer, the test clip lies inside it: start, end and path come from its telemetry (exact)
This script calibrates an exact-match threshold on the labelled same-end training pairs, checks its precision, counts
test->train and test->test links and compares the linked labels with our current submission.

  python clip_links2.py --sub ../subs/final_v43_v53.csv
"""
import argparse
import pickle

import numpy as np
import pandas as pd

from f1common import nfc


def nn(Q, D, excl=None, bs=2048, k=1):
    d2 = (D ** 2).sum(1); best = np.full(len(Q), np.inf, np.float32); arg = np.full(len(Q), -1)
    for a in range(0, len(Q), bs):
        q = Q[a:a + bs]
        dist = ((q ** 2).sum(1)[:, None] + d2[None] - 2 * q @ D.T) / Q.shape[1]
        if excl is not None:
            e = excl[a:a + bs]; m = e >= 0
            dist[np.where(m)[0], e[m]] = np.inf
        j = dist.argmin(1); best[a:a + bs] = dist[np.arange(len(q)), j]; arg[a:a + bs] = j
    return best, arg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--ends", default="../feats/clip_ends.npz")
    ap.add_argument("--sub", default="../subs/final_v43_v53.csv")
    ap.add_argument("--priors", default="../feats/priors_full.pkl")
    ap.add_argument("--out", default="../feats/clip_links_exact.csv")
    a = ap.parse_args()
    z = np.load(a.ends, allow_pickle=True)
    ids = z["ids"].astype(str); F = z["F"].astype(np.float32); L = z["L"].astype(np.float32); sp = z["split"].astype(str)
    pos = {c: i for i, c in enumerate(ids)}
    tr = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc)
    tr = tr[tr.clip_id.isin(pos)].set_index("clip_id")
    pri = pickle.load(open(a.priors, "rb")); LEN = {nfc(t): r["geom"].L for t, r in pri["tracks"].items()}
    # ---- calibration on labelled same-end train pairs ----
    g = tr.reset_index().groupby(["track", tr.reset_index().fraction_end.round(6)]).clip_id.apply(list)
    same = [(x, y) for l in g if len(l) > 1 for x, y in zip(l[:-1], l[1:])]
    dsame = np.array([((L[pos[x]] - L[pos[y]]) ** 2).mean() for x, y in same])
    print(f"labelled same-end train pairs: {len(same)}; last-last distance median {np.median(dsame):.4f}, "
          f"p90 {np.percentile(dsame, 90):.4f}, p99 {np.percentile(dsame, 99):.4f}, max {dsame.max():.4f}")
    itr = np.where(sp == "train")[0]; ite = np.where(sp == "test")[0]
    # train->train nearest (excluding self): precision of thresholds
    b, j = nn(L[itr], L[itr], excl=np.arange(len(itr)))
    ea = tr.loc[ids[itr]]; eb = tr.loc[ids[itr][j]]
    ok = (ea.track.to_numpy() == eb.track.to_numpy()) & (np.abs(ea.fraction_end.to_numpy() - eb.fraction_end.to_numpy()) < 1e-5)
    print("train->train last-frame nearest neighbour: threshold -> links, share whose labels have the same end")
    for t in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3):
        m = b < t
        print(f"  d < {t:<5}: {m.sum():6d} links ({m.mean()*100:5.1f}% of train), precision {ok[m].mean()*100 if m.any() else 0:5.1f}%")
    rec = ok & (b < 0.05)
    print(f"  recall of labelled same-end clips at d < 0.05: {rec.sum()} of {sum(len(l) for l in g if len(l) > 1)}")
    thr = max([t for t in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2) if ok[b < t].mean() >= 0.97] or [0.01])
    print(f"exact-match threshold (precision >= 97%): {thr}")
    # ---- test links ----
    out = []
    for kind, Q, D in (("end", L, L), ("start", F, F)):
        bt, jt = nn(Q[ite], Q[itr])
        for q, d, r in zip(ite, bt, jt):
            if d < thr:
                out.append(dict(test_id=ids[q], train_id=ids[itr][r], kind=kind, d=float(d)))
    X = pd.DataFrame(out)
    # test->test (same end) groups
    bb, jj = nn(L[ite], L[ite], excl=np.arange(len(ite)))
    print(f"test clips sharing their LAST frame with a train clip: {(X.kind == 'end').sum() if len(X) else 0} "
          f"({100*(X.kind == 'end').sum()/len(ite) if len(X) else 0:.1f}%), FIRST frame: {(X.kind == 'start').sum() if len(X) else 0}; "
          f"with another test clip (last frame): {(bb < thr).sum()} ({100*(bb < thr).mean():.1f}%)")
    if not len(X):
        return
    # ---- what the links say vs our submission ----
    sub = pd.read_csv(a.sub, encoding="utf-8").set_index("clip_id"); sub["track"] = sub.track.map(nfc)
    X["train_track"] = tr.loc[X.train_id].track.values
    X["train_start"] = tr.loc[X.train_id].fraction_start.values; X["train_end"] = tr.loc[X.train_id].fraction_end.values
    X["train_dur"] = tr.loc[X.train_id].duration_s.values
    X["our_track"] = sub.track.reindex(X.test_id).values
    X["our_start"] = sub.fraction_start.reindex(X.test_id).values; X["our_end"] = sub.fraction_end.reindex(X.test_id).values
    Lx = X.train_track.map(LEN)
    X["track_agree"] = X.our_track == X.train_track
    X["err_m"] = np.where(X.kind == "end", (X.our_end - X.train_end).abs() * Lx, (X.our_start - X.train_start).abs() * Lx)
    X.to_csv(a.out, index=False)
    for k in ("end", "start"):
        m = X.kind == k
        if not m.any():
            continue
        e = X[m & X.track_agree].err_m
        print(f"[{k}] {m.sum()} linked test clips: our circuit agrees {X[m].track_agree.mean()*100:.1f}%; our {k} error vs the linked "
              f"label: median {e.median():.1f} m, mean {e.mean():.1f} m, > 20 m {(e > 20).mean()*100:.1f}%, > 100 m {(e > 100).mean()*100:.1f}%")
    print("linked test clips per circuit (end links):")
    print(X[X.kind == "end"].train_track.str[5:].value_counts().to_string())
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
