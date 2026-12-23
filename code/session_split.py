"""Grouped ("other session") validation split for the seen circuits.

Test clips on seen circuits look less like the training bank than random
validation clips do (shift_check.py: AUC 0.78), most likely because they come
from other sessions (light, weather, time of day, car). train.csv has no
session column, so sessions are approximated by appearance: per circuit, the
clips' mean frame descriptors are clustered (k-means) and whole clusters are
held out until ~--frac of the circuit's clips are in validation.

Writes ../data/val_grp_ids.txt and ../data/session_clusters.csv.
Check that it behaves like test with retrieve.py eval (--ids val_grp_ids.txt)
+ the AUC printed by run_day1.sh: it should be well below 0.78.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from f1common import nfc
from retrieve import load_emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--emb", default="../feats/emb_cpu_train_s*of4.npz")
    ap.add_argument("--frac", type=float, default=0.12)
    ap.add_argument("--exclude_tracks", default="2025_hungarian,2025_canadian,2025_austrian")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    tr = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc)
    excl = set(nfc(t) for t in a.exclude_tracks.split(",") if t)
    E = load_emb(a.emb)
    clips = E["clips"].astype(str)
    emb = E["emb"].astype(np.float32)
    mean = np.zeros((len(clips), emb.shape[1]), np.float32)
    np.add.at(mean, E["clip"], emb)
    mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-6)
    m = pd.DataFrame({"clip_id": clips, "i": np.arange(len(clips))}).merge(tr[["clip_id", "track"]], on="clip_id")
    rows, val = [], []
    for t, g in m.groupby("track"):
        n = len(g)
        if t in excl:
            rows += [dict(clip_id=c, track=t, cluster=-1, val=False) for c in g.clip_id]; continue
        k = 5 if n >= 150 else 4 if n >= 60 else 3 if n >= 30 else 2
        lab = KMeans(k, n_init=10, random_state=a.seed).fit_predict(mean[g.i.to_numpy()])
        sizes = np.bincount(lab, minlength=k)
        order = rng.permutation(k)
        chosen, tot = [], 0
        for c in order:
            if sizes[c] > 0.35 * n or tot >= a.frac * n:
                continue
            chosen.append(c); tot += sizes[c]
        if not chosen:
            chosen = [int(np.argmin(sizes))]
        isv = np.isin(lab, chosen)
        val += g.clip_id[isv].tolist()
        rows += [dict(clip_id=c, track=t, cluster=int(l), val=bool(v)) for c, l, v in zip(g.clip_id, lab, isv)]
        print(f"[sess] {t:22s} {n:5d} clips, k={k}, sizes {sizes.tolist()}, held out clusters {sorted(int(c) for c in chosen)} "
              f"= {isv.sum()} clips ({100*isv.mean():.0f}%)")
    # keep the original validation clips of the simulated held-out circuits in the split: retrieve.py
    # needs them to set the unknown-circuit threshold, learn_seq.py reports them as "held-out circuits"
    old = [l.strip() for l in open(f"{a.data_dir}/val_ids.txt") if l.strip()]
    hv = [c for c in old if c in set(m[m.track.isin(excl)].clip_id)]
    val += hv
    print(f"[sess] + {len(hv)} original validation clips of the simulated held-out circuits")
    pd.DataFrame(rows).to_csv(f"{a.data_dir}/session_clusters.csv", index=False, encoding="utf-8")
    open(f"{a.data_dir}/val_grp_ids.txt", "w").write("\n".join(val) + "\n")
    print(f"[sess] grouped validation: {len(val)} clips -> {a.data_dir}/val_grp_ids.txt")


if __name__ == "__main__":
    main()
