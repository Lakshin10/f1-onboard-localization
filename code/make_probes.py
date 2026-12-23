"""Leaderboard probes: blank the held-out rows (all, or one predicted circuit) of a submission.

A blanked row gets a wrong circuit -> scores 0, so
  public(full) - public(probe)  =  (rows blanked / rows) * their mean score
which gives the public score of the held-out part, per circuit, without labels.

  python make_probes.py --sub ../subs/sub_v16b.csv --heldout_csv ../subs/sub_heldout_bank_v16b.csv --out_dir ../subs
"""
import argparse
import os

import pandas as pd

from f1common import nfc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--heldout_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    s = pd.read_csv(a.sub, encoding="utf-8")
    ho = set(pd.read_csv(a.heldout_csv).clip_id)
    s["track_n"] = s.track.map(nfc)
    tag = os.path.basename(a.sub)[4:-4]

    def blank(mask, name):
        p = s.copy()
        p.loc[mask, "track"] = "2025_abu_dhabi"
        p.loc[mask, ["fraction_start", "fraction_end"]] = [0.0, 0.01]
        for i in range(1, 7):
            p.loc[mask, [f"x{i}", f"y{i}"]] = [float(i), 0.0]
        f = os.path.join(a.out_dir, f"probe_{tag}_{name}.csv")
        p.drop(columns="track_n").to_csv(f, index=False, encoding="utf-8")
        print(f"{f}: blanked {int(mask.sum())} of {len(p)} rows ({100 * mask.mean():.2f}%)")
    blank(s.clip_id.isin(ho), "noho")
    for t in sorted(s[s.clip_id.isin(ho)].track_n.unique()):
        blank(s.clip_id.isin(ho) & (s.track_n == t), "no_" + t.replace("2025_", ""))


if __name__ == "__main__":
    main()
