#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v62
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v62 (CPU): last-day files around final_v61_e (A+D, public 0.90068).
#  member E = geometry with an even wider distance-scale range (kappa 0.86-1.14 / 0.01, start 2.5 m), eval + test
#  files (all built on final_v58 like v61; only rows still equal to the v43 seen rows are replaced):
#    final_v62_d    D alone                (is D itself the gain?)
#    final_v62_ade  A+D+E mean
#    final_v62_de   D+E mean
#    final_v62_hedge  final_v61_e seen rows on final_v56b (best seen rows + the other unseen treatment) = pick-2 hedge
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
GE="--grid 2.5 --bin 10 --kappas 0.86,1.14,0.01"
echo "===== eval member E ($(date +%H:%M)) ====="
python -u seen_align5.py --mode eval $GE --priors ../feats/priors_val.pkl --bank ../feats/emb_ft_train.npz \
  --ids ../data/val_grp_ids.txt --exclude_tracks $H --yaw_dir ../feats/yaw_aens --base ../feats/ret_grpS_ft_val.csv \
  --w_apps 320 --deltas 100 --p2s 1.0 --extras 2 --blend_ws 0.5 --ref none --workers 22 \
  --out ../feats/s61E_val.csv < /dev/null | grep --line-buffered -E "usable|cfg|best"
echo "===== fusion eval ($(date +%H:%M)) ====="
S=""; for M in A D E; do S="$S,$M=../feats/s61${M}_val.csv:../subs/sub_seen_v61${M}.csv"; done
python -u fuse_pick.py --mode eval --sets ${S:1} --priors ../feats/priors_val.pkl --weights ../feats/w_seen.csv \
  --tracks 2025_monaco,2025_belgian,2025_spanish,2025_italian,2025_mexico_city,2025_las_vegas,2025_qatar,2025_chinese,2025_australian,2025_azerbaijan \
  --combos "A+D,A+E,D+E,A+D+E" --ref_rows A --gain 0.001 --max_drop 0.01 --pick ../feats/v62_pick.json < /dev/null | grep -E "run|:mean|^ +[ADE] |simulation"
echo "===== test member E ($(date +%H:%M)) ====="
python -u seen_align5.py --mode test $GE --priors ../feats/priors_full.pkl --bank ../feats/emb_ftall_train.npz \
  --query ../feats/emb_ftall_validation.npz --yaw_dir ../feats/yaw_fused2 --base ../subs/sub_v39.csv \
  --skip_ids ../subs/sub_heldout_align_v39.csv --config ../feats/s61E_val_best.json --workers 22 \
  --out ../subs/sub_seen_v61E.csv < /dev/null | grep --line-buffered -E "usable|cfg|test"
python - << 'EOF'
import pickle
import numpy as np, pandas as pd
from f1common import nfc
from fuse_pick import fuse_n
pri = pickle.load(open("../feats/priors_full.pkl", "rb")); L = {nfc(t): r["geom"].L for t, r in pri["tracks"].items()}
cols = ["fraction_start", "fraction_end"]
f0 = pd.read_csv("../subs/final_v58.csv", encoding="utf-8").set_index("clip_id")
o = pd.read_csv("../subs/sub_seen_align_v43.csv", encoding="utf-8").set_index("clip_id")
ids = o.index.intersection(f0.index)
same = ids[(np.abs(f0.loc[ids, cols].to_numpy() - o.loc[ids, cols].to_numpy()).max(1) < 1e-7)
           & (f0.loc[ids, "track"] == o.loc[ids, "track"]).to_numpy()]
for tag, combo in {"d": "D", "ade": "A+D+E", "de": "D+E"}.items():
    dfs = [pd.read_csv(f"../subs/sub_seen_v61{m}.csv", encoding="utf-8") for m in combo.split("+")]
    n = (fuse_n(dfs, L, 50.0, "mean")[0] if len(dfs) > 1 else dfs[0]).set_index("clip_id")
    f = f0.copy(); num = [c for c in n.columns if c != "track"]; s = same.intersection(n.index)
    f.loc[s, num] = n.loc[s, num].values
    f.reset_index().to_csv(f"../subs/final_v62_{tag}.csv", index=False, encoding="utf-8")
    print(f"[v62] final_v62_{tag}.csv ({combo}): {len(s)} seen rows replaced")
# hedge: final_v61_e's changed seen rows on final_v56b
e = pd.read_csv("../subs/final_v61_e.csv", encoding="utf-8").set_index("clip_id")
b = pd.read_csv("../subs/final_v56b.csv", encoding="utf-8").set_index("clip_id")
num = [c for c in e.columns if c != "track"]
ch = e.index[(np.abs(e[num].to_numpy() - f0.loc[e.index, num].to_numpy()).max(1) > 1e-9)]
ok = ch[(b.loc[ch, "track"] == f0.loc[ch, "track"]).to_numpy()
        & (np.abs(b.loc[ch, num].to_numpy() - f0.loc[ch, num].to_numpy()).max(1) < 1e-9)]
b.loc[ok, num] = e.loc[ok, num].values
b.reset_index().to_csv("../subs/final_v62_hedge.csv", index=False, encoding="utf-8")
uns = (np.abs(b[num].to_numpy() - e.loc[b.index, num].to_numpy()).max(1) > 1e-9).sum()
print(f"[v62] final_v62_hedge.csv: final_v56b + {len(ok)} of {len(ch)} v61_e seen rows; differs from final_v61_e on {uns} rows")
EOF
echo "[v62] done"
EOP
