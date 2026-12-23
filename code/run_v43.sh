#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v43
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v43 (CPU): seen alignment, round 3. Grid: weight 320/640 x pass-2 share 0/0.7/1.0 x extra query-bank passes 1/2
#  x variants align/avg/hyb x span blend 0/0.25/0.5/0.75 (weight of the learned distance in the end; the rest is the
#  alignment's kappa * D). Also prints circuit errors (wrong track) on the grouped split. Gate: best must beat the v42
#  configuration (w320_d100_p0.7_x1_hyb_b0.75, in the same grid) by >= 0.002 -> sub_v43 (sub_v39 seen rows replaced).
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
echo "===== 1. seen alignment round 3 (grouped split) ====="
python -u seen_align3.py --mode eval --priors ../feats/priors_val.pkl --bank ../feats/emb_ft_train.npz --ids ../data/val_grp_ids.txt --exclude_tracks $H --yaw_dir ../feats/yaw_aens --base ../feats/ret_grpS_ft_val.csv --w_apps 320,640 --deltas 100 --p2s 0,0.7,1.0 --extras 1,2 --blend_ws 0,0.25,0.5,0.75 --workers 10 --out ../feats/salign3_val.csv < /dev/null | grep -vE "cfg w_app"
GO=$(python -c "import json; b = json.load(open('../feats/salign3_val_best.json')); print(1 if b['score'] - b['ref'] >= 0.002 else 0)")
if [ "$GO" != "1" ]; then echo "[v43] no gain over the v42 configuration -> keep sub_v42"; echo "[v43] done"; exit 0; fi
echo "===== 2. test -> sub_v43 ====="
python -u seen_align3.py --mode test --priors ../feats/priors_full.pkl --bank ../feats/emb_ftall_train.npz --query ../feats/emb_ftall_validation.npz --yaw_dir ../feats/yaw_fused2 --base ../subs/sub_v39.csv --skip_ids ../subs/sub_heldout_align_v39.csv --config ../feats/salign3_val_best.json --out ../subs/sub_seen_align_v43.csv < /dev/null
python - << 'EOF'
import pandas as pd
s = pd.read_csv("../subs/sub_v39.csv", encoding="utf-8").set_index("clip_id")
h = pd.read_csv("../subs/sub_seen_align_v43.csv", encoding="utf-8").set_index("clip_id")
s.loc[h.index, h.columns] = h.values
s.reset_index().to_csv("../subs/sub_v43.csv", index=False, encoding="utf-8")
print(f"[v43] sub_v43.csv: {len(s)} rows, {len(h)} seen rows replaced")
EOF
echo "[v43] done"
EOP
