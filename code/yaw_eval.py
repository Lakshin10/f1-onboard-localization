"""TRUE heading error of yaw dirs on the training clips of given circuits (simulation unseen circuits).
  python yaw_eval.py --dirs a,b,c --tracks 2025_hungarian,...
"""
import argparse
import os

import numpy as np
import pandas as pd

from f1common import nfc

ap = argparse.ArgumentParser()
ap.add_argument("--dirs", required=True)
ap.add_argument("--tracks", required=True)
ap.add_argument("--data_dir", default="../data")
a = ap.parse_args()
tr = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc)
H = set(nfc(t) for t in a.tracks.split(","))
ids = tr[tr.track.isin(H)].clip_id.tolist(); c2t = dict(zip(tr.clip_id, tr.track))
tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "heading_deg"])
tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
dirs = [d for d in a.dirs.split(",") if d]
common = [c for c in ids if c in tel.groups and all(os.path.exists(os.path.join(d, c + ".npz")) for d in dirs)]
rows = []
for d in dirs:
    for c in common:
        z = np.load(os.path.join(d, c + ".npz")); g = tel.get_group(c); t = z["t"][: len(z["yaw"]) + 1]
        h = np.interp(t, g.t_s, g.heading_deg); h = h - h[0]
        hp = np.concatenate([[0], np.cumsum(z["yaw"])])
        rows.append(dict(dir=os.path.basename(d), track=c2t[c][5:9], rms=np.sqrt(np.mean((hp - h) ** 2))))
r = pd.DataFrame(rows)
print(f"[yaw_eval] {len(common)} clips with files in every dir")
print(r.groupby("dir", sort=False).rms.agg(med="median", mean="mean", p90=lambda x: x.quantile(.9), gt15=lambda x: (x > 15).mean()).round(3).to_string())
print(r.pivot_table(index="dir", columns="track", values="rms", aggfunc="median", sort=False).round(2).to_string())
