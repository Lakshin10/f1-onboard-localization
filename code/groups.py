"""Are training clips cut from the same lap? (sibling clips -> leaky random validation)

Two clips are siblings if they are on the same circuit and share fraction_start or
fraction_end exactly (same source lap cut at different points), confirmed with
telemetry: identical speed at the same lap position. Union-find -> groups.
Prints how many validation clips have siblings in the training bank and writes
data/groups.csv (clip_id, group) for a grouped validation split.

  python groups.py --data_dir ../data
"""
import argparse

import numpy as np
import pandas as pd

from f1common import nfc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data")
    a = ap.parse_args()
    tr = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8")
    tr["track"] = tr.track.map(nfc)
    val = set(l.strip() for l in open(f"{a.data_dir}/val_ids.txt") if l.strip())
    par = {c: c for c in tr.clip_id}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for col in ("fraction_start", "fraction_end"):
        for _, g in tr.groupby(["track", tr[col].round(6)]):
            ids = g.clip_id.tolist()
            for c in ids[1:]:
                par[find(c)] = find(ids[0])
    tr["group"] = [find(c) for c in tr.clip_id]
    sz = tr.group.value_counts()
    print(f"[grp] {len(tr)} clips -> {len(sz)} groups; group size distribution:")
    print(sz.value_counts().sort_index().head(15).to_string())
    print(f"[grp] clips in a group of >= 2: {100 * (tr.group.map(sz) >= 2).mean():.1f}%")
    g_val = tr[tr.clip_id.isin(val)]
    bank = tr[~tr.clip_id.isin(val)]
    has_sib = g_val.group.isin(set(bank.group))
    print(f"[grp] validation clips with a sibling in the training bank: {has_sib.sum()}/{len(g_val)} "
          f"({100 * has_sib.mean():.1f}%)")
    # telemetry check on a few sibling pairs: same lap position -> same speed?
    try:
        multi = tr[tr.group.map(sz) >= 2].groupby("group").clip_id.apply(list).head(30)
        need = {c for l in multi for c in l[:2]}
        tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m", "speed_mps"])
        tel = tel[tel.clip_id.isin(need)]
        d = []
        for l in multi:
            A = tel[tel.clip_id == l[0]]; B = tel[tel.clip_id == l[1]]
            if len(A) < 3 or len(B) < 3:
                continue
            # nearest point of B for each point of A (position), compare speed
            pa = A[["x_m", "y_m"]].to_numpy(); pb = B[["x_m", "y_m"]].to_numpy()
            dist = np.sqrt(((pa[:, None] - pb[None]) ** 2).sum(-1))
            j = dist.argmin(1); close = dist[np.arange(len(pa)), j] < 1.0
            if close.sum() >= 3:
                d.append(np.median(np.abs(A.speed_mps.to_numpy()[close] - B.speed_mps.to_numpy()[j[close]])))
        if d:
            print(f"[grp] sibling pairs checked: {len(d)}; median |speed difference| at the same spot: "
                  f"{np.median(d):.3f} m/s (about 0 = same lap, several m/s = different laps)")
    except Exception as e:  # noqa
        print(f"[grp] telemetry check skipped: {e}")
    tr[["clip_id", "track", "group"]].to_csv(f"{a.data_dir}/groups.csv", index=False, encoding="utf-8")
    print(f"[grp] wrote {a.data_dir}/groups.csv")


if __name__ == "__main__":
    main()
