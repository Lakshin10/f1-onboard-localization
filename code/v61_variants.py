"""v61 extra submissions: other fusion combos of the v61 seen members (test rows written by run_v61.sh), each put into
final_v58 the same way as final_v61 (only rows that are still the v43 seen rows are replaced).

  python v61_variants.py            -> subs/final_v61_<tag>.csv for every combo below
"""
import pickle
import sys

import numpy as np
import pandas as pd

from f1common import nfc
from fuse_pick import fuse_n

COMBOS = {"g": "A+D+V", "h": "A+D+W1+W6", "i": "A+D+V+W1+W6", "j": "A+W1+W6"}

pri = pickle.load(open("../feats/priors_full.pkl", "rb"))
L = {nfc(t): r["geom"].L for t, r in pri["tracks"].items()}
cols = ["fraction_start", "fraction_end"]
f0 = pd.read_csv("../subs/final_v58.csv", encoding="utf-8").set_index("clip_id")
o = pd.read_csv("../subs/sub_seen_align_v43.csv", encoding="utf-8").set_index("clip_id")
ids = o.index.intersection(f0.index)
same = ids[(np.abs(f0.loc[ids, cols].to_numpy() - o.loc[ids, cols].to_numpy()).max(1) < 1e-7)
           & (f0.loc[ids, "track"] == o.loc[ids, "track"]).to_numpy()]
ref = pd.read_csv("../subs/final_v61.csv", encoding="utf-8").set_index("clip_id")
for tag, combo in COMBOS.items():
    if len(sys.argv) > 1 and tag not in sys.argv[1:]:
        continue
    dfs = [pd.read_csv(f"../subs/sub_seen_v61{m}.csv", encoding="utf-8") for m in combo.split("+")]
    n, frac = fuse_n(dfs, L, 50.0, "mean")
    n = n.set_index("clip_id")
    f = f0.copy()
    num = [c for c in n.columns if c != "track"]
    s = same.intersection(n.index)
    f.loc[s, num] = n.loc[s, num].values
    out = f"../subs/final_v61_{tag}.csv"
    f.reset_index().to_csv(out, index=False, encoding="utf-8")
    dv = (np.abs(f.loc[s, "fraction_start"] - ref.loc[s, "fraction_start"]) > 1e-4).sum()
    d58 = (np.abs(f.loc[s, "fraction_start"] - f0.loc[s, "fraction_start"]) > 1e-4).sum()
    print(f"[v61x] {tag} {combo}: fused {frac*100:.1f}%, {len(s)} rows replaced; starts differ from final_v58 on {d58}, "
          f"from final_v61 on {dv} -> {out}")
