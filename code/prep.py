"""Small helpers.

  python prep.py split   --data_dir DATA --n 1500 --out val_ids.txt
      stratified random sample of train clips for local validation
  python prep.py trivial --data_dir DATA --out sub_trivial.csv
      format-only submission (no video): most common track, straight path.
      Use it only to check the Kaggle upload works; it will score near 0.
"""
import argparse

import numpy as np
import pandas as pd

from f1common import SUB_COLS, check_submission, nfc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "trivial"])
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8")
    train["track"] = train.track.map(nfc)

    if a.cmd == "split":
        frac = a.n / len(train)
        val = train.groupby("track").sample(frac=frac, random_state=a.seed)
        val.clip_id.to_csv(a.out, index=False, header=False)
        print(f"[split] {len(val)} clips -> {a.out}")
        print(val.track.value_counts().to_string())
    else:
        sample = pd.read_csv(f"{a.data_dir}/sample_submission.csv")
        top = train.track.value_counts().idxmax()
        span = (train.fraction_end - train.fraction_start)[train.track == top].median()
        sub = pd.DataFrame({"clip_id": sample.clip_id.astype(str), "track": top,
                            "fraction_start": 0.5, "fraction_end": 0.5 + span})
        for k in range(6):
            sub[f"x{k+1}"] = 10.0 * k
            sub[f"y{k+1}"] = 0.0
        sub = sub[SUB_COLS]
        check_submission(sub, sample.clip_id.astype(str).tolist())
        sub.to_csv(a.out, index=False, encoding="utf-8")
        print(f"[trivial] track={top}, span={span:.4f} -> {a.out}")


if __name__ == "__main__":
    main()
