"""Last-day files: fused seen members (sub_seen_v61<M>.csv) put on final_v58 (or on final_v56b with @56b).

  python v63_files.py e=E hedge_de=D+E@56b f=F ef=E+F def=D+E+F
Only rows that are still the v43 seen rows in final_v58 are replaced (exact-match / link rows untouched); on final_v56b
only where its row equals final_v58's.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

from f1common import nfc
from fuse_pick import fuse_n

pri = pickle.load(open("../feats/priors_full.pkl", "rb"))
L = {nfc(t): r["geom"].L for t, r in pri["tracks"].items()}
cols = ["fraction_start", "fraction_end"]
f0 = pd.read_csv("../subs/final_v58.csv", encoding="utf-8").set_index("clip_id")
o = pd.read_csv("../subs/sub_seen_align_v43.csv", encoding="utf-8").set_index("clip_id")
ids = o.index.intersection(f0.index)
same = ids[(np.abs(f0.loc[ids, cols].to_numpy() - o.loc[ids, cols].to_numpy()).max(1) < 1e-7)
           & (f0.loc[ids, "track"] == o.loc[ids, "track"]).to_numpy()]
for arg in sys.argv[1:]:
    tag, spec = arg.split("=")
    combo, base = (spec.split("@") + ["58"])[:2]
    paths = [f"../subs/sub_seen_v61{m}.csv" for m in combo.split("+")]
    if not all(os.path.exists(p) for p in paths):
        print(f"[v63] {tag}: missing member rows {[p for p in paths if not os.path.exists(p)]} -> skipped"); continue
    dfs = [pd.read_csv(p, encoding="utf-8") for p in paths]
    n = (fuse_n(dfs, L, 50.0, "mean")[0] if len(dfs) > 1 else dfs[0]).set_index("clip_id")
    b = f0 if base == "58" else pd.read_csv(f"../subs/final_v{base}.csv", encoding="utf-8").set_index("clip_id")
    f = b.copy(); num = [c for c in n.columns if c != "track"]
    s = same.intersection(n.index).intersection(f.index)
    s = s[(np.abs(f.loc[s, num].to_numpy() - f0.loc[s, num].to_numpy()).max(1) < 1e-9) & (f.loc[s, "track"] == f0.loc[s, "track"]).to_numpy()]
    f.loc[s, num] = n.loc[s, num].values
    out = f"../subs/final_v63_{tag}.csv"
    f.reset_index().to_csv(out, index=False, encoding="utf-8")
    print(f"[v63] {out}: {combo} on final_v{base}, {len(s)} seen rows replaced")
