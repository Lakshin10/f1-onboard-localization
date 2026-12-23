#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v42
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v42 (CPU): seen alignment, round 2. Grid: appearance weight 40/80/160/320 x jump threshold 20/50/100 x pass-2 bank
#  (p2 = 0 off, 0.7 = also the top 70% of aligned query clips of the circuit) x variants align / avg / hyb
#  (hyb = start averaged with svoteP, path from the aligned start). Gate: best must beat the v40 configuration
#  (w40_d20_p0_align, run in the same grid) by >= 0.002 on the grouped split -> sub_v42 (sub_v39 seen rows replaced).
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
echo "===== 1. seen alignment round 2 (grouped split) ====="
python -u seen_align2.py --mode eval --priors ../feats/priors_val.pkl --bank ../feats/emb_ft_train.npz --ids ../data/val_grp_ids.txt --exclude_tracks $H --yaw_dir ../feats/yaw_aens --base ../feats/ret_grpS_ft_val.csv --w_apps 40,80,160,320 --deltas 20,50,100 --p2s 0,0.7 --workers 12 --out ../feats/salign2_val.csv < /dev/null | grep -vE "cfg w_app"
GO=$(python -c "import json; b = json.load(open('../feats/salign2_val_best.json')); print(1 if b['score'] - b['ref'] >= 0.002 else 0)")
if [ "$GO" != "1" ]; then echo "[v42] no gain over the v40 configuration -> keep sub_v40"; echo "[v42] done"; exit 0; fi
echo "===== 2. test -> sub_v42 ====="
python -u seen_align2.py --mode test --priors ../feats/priors_full.pkl --bank ../feats/emb_ftall_train.npz --query ../feats/emb_ftall_validation.npz --yaw_dir ../feats/yaw_fused2 --base ../subs/sub_v39.csv --skip_ids ../subs/sub_heldout_align_v39.csv --config ../feats/salign2_val_best.json --out ../subs/sub_seen_align_v42.csv < /dev/null
python - << 'EOF'
import pandas as pd
s = pd.read_csv("../subs/sub_v39.csv", encoding="utf-8").set_index("clip_id")
h = pd.read_csv("../subs/sub_seen_align_v42.csv", encoding="utf-8").set_index("clip_id")
s.loc[h.index, h.columns] = h.values
s.reset_index().to_csv("../subs/sub_v42.csv", index=False, encoding="utf-8")
print(f"[v42] sub_v42.csv: {len(s)} rows, {len(h)} seen rows replaced")
EOF
echo "[v42] done"
EOP
