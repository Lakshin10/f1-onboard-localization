#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_rev
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Reverse routing check: test clips the gate sent to SEEN circuits, but which may be from the 3 unseen circuits.
# Candidates = seen-routed clips (sub_v33c) whose fine-tuned retrieval share is < 0.6. For each: yaw+speed matcher
# fit (heading rmse) on its predicted seen circuit vs on each unseen circuit. A clip that fits an unseen circuit
# well and its seen circuit badly is a candidate to move. Writes ../feats/rev_table.csv; nothing is submitted.
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
python - << 'EOF'
import pandas as pd
sub = pd.read_csv("../subs/sub_v33c.csv", encoding="utf-8")
ho = set(pd.read_csv("../subs/sub_heldout_bank_v33c.csv", encoding="utf-8").clip_id)
ft = pd.read_csv("../subs/ret_ftallP_test_diag.csv", encoding="utf-8").set_index("clip_id")
s = sub[~sub.clip_id.isin(ho)].copy(); s["share"] = ft.reindex(s.clip_id).share.values
print(f"[rev] seen-routed test clips {len(s)}; ft share quantiles", s.share.quantile([.01, .05, .1, .25, .5]).round(3).to_dict())
c = s[s.share < 0.6]
print(f"[rev] candidates (ft share < 0.6): {len(c)}; by predicted circuit:", c.track.value_counts().head(12).to_dict())
open("../feats/rev_ids.txt", "w").write("\n".join(c.clip_id) + "\n")
c[["clip_id", "track"]].to_csv("../feats/rev_track.csv", index=False, encoding="utf-8")
EOF
for T in 2025_dutch 2025_miami 2025_são_paulo; do
  python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --yaw_dir ../feats/yaw_mix3 --gain 1.0 --sigma 3 --sigma_v 0.05 --cauchy_c 15 --workers 22 --ids ../feats/rev_ids.txt --restrict_tracks $T --out ../feats/rev_$T.csv < /dev/null | grep -E "\[test\] [0-9]+ clips" || true
done
python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --yaw_dir ../feats/yaw_mix3 --gain 1.0 --sigma 3 --sigma_v 0.05 --cauchy_c 15 --workers 22 --ids ../feats/rev_ids.txt --track_csv ../feats/rev_track.csv --out ../feats/rev_seen.csv < /dev/null | grep -E "\[test\] [0-9]+ clips" || true
python - << 'EOF'
import numpy as np, pandas as pd
TT = ["2025_dutch", "2025_miami", "2025_são_paulo"]
ft = pd.read_csv("../subs/ret_ftallP_test_diag.csv", encoding="utf-8").set_index("clip_id")
tr = pd.read_csv("../feats/rev_track.csv", encoding="utf-8").set_index("clip_id")
seen = pd.read_csv("../feats/rev_seen_diag.csv", encoding="utf-8").set_index("clip_id")
R = pd.DataFrame({"seen_track": tr.track, "ft_share": ft.reindex(tr.index).share, "rmse_seen": seen.reindex(tr.index).rmse_deg})
for t in TT:
    R["rmse_" + t[5:10]] = pd.read_csv(f"../feats/rev_{t}_diag.csv", encoding="utf-8").set_index("clip_id").reindex(tr.index).rmse_deg
uc = ["rmse_" + t[5:10] for t in TT]
R["best_unseen"] = R[uc].idxmin(axis=1).str[5:]; R["rmse_unseen"] = R[uc].min(axis=1)
R["gap"] = R.rmse_seen - R.rmse_unseen
R.to_csv("../feats/rev_table.csv", encoding="utf-8")
print("\n==== reverse check: heading rmse (deg) on the predicted SEEN circuit vs the best UNSEEN circuit ====")
print("all candidates:", len(R), " rmse_seen median %.1f, rmse_unseen median %.1f" % (R.rmse_seen.median(), R.rmse_unseen.median()))
for g in [0, 3, 6, 10]:
    m = (R.gap > g) & (R.rmse_unseen < 8)
    print(f"  unseen fits better by > {g:2d} deg and unseen rmse < 8: {m.sum():4d}   by unseen circuit {R[m].best_unseen.value_counts().to_dict()}")
print("\nby ft share band (clips with gap > 6 and unseen rmse < 8):")
for lo, hi in [(0, .3), (.3, .45), (.45, .6)]:
    b = R[(R.ft_share >= lo) & (R.ft_share < hi)]
    m = (b.gap > 6) & (b.rmse_unseen < 8)
    print(f"  share {lo:.2f}-{hi:.2f}: {len(b):4d} clips, {m.sum():4d} candidates")
print("\nreference: genuine seen clips should fit their own circuit at ~4-7 deg; the 3 genuine unseen clusters fit at 5.7-6.8 deg")
print("[rev] done")
EOF
EOP
