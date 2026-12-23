#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v40
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v40 (CPU): SEEN circuits - port of the unseen alignment with a LABELLED bank (training frames at telemetry positions).
#  1. grouped split: svoteP rows (the current seen method) from retrieve.py
#  2. seen_align.py eval: w_app 0/5/10/20/40 x delta 5/20, align/avg, scored after the 0.75 span blend vs svoteP
#  3. test only if the best beats svoteP by >= 0.002: seen rows of sub_v39 re-placed -> sub_v40
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
echo "===== 1. grouped split: svoteP rows ====="
if [ ! -f ../feats/ret_grpS_ft_val.csv ]; then
  OMP_NUM_THREADS=24 python -u retrieve.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --bank ../feats/emb_ft_train.npz --ids ../data/val_grp_ids.txt --exclude_bank_tracks $H --end_mode svoteP --speed_dir ../feats/yaw_aens --speed_sigmas 0.12 --blend_w 0.75 --out ../feats/ret_grpS_ft_val.csv < /dev/null | grep -E "learned speed|svoteP" || true
fi
echo "===== 2. seen alignment (grouped split) ====="
python -u seen_align.py --mode eval --priors ../feats/priors_val.pkl --bank ../feats/emb_ft_train.npz --ids ../data/val_grp_ids.txt --exclude_tracks $H --yaw_dir ../feats/yaw_aens --base ../feats/ret_grpS_ft_val.csv --w_apps 0,5,10,20,40 --deltas 5,20 --workers 9 --out ../feats/salign_val.csv < /dev/null | grep -vE "cfg w_app"
GO=$(python -c "import json; b = json.load(open('../feats/salign_val_best.json')); print(1 if b['score'] - b['input'] >= 0.002 else 0)")
if [ "$GO" != "1" ]; then echo "[v40] no gain over svoteP -> keep the current seen rows"; echo "[v40] done"; exit 0; fi
echo "===== 3. test -> sub_v40 ====="
python -u seen_align.py --mode test --priors ../feats/priors_full.pkl --bank ../feats/emb_ftall_train.npz --query ../feats/emb_ftall_validation.npz --yaw_dir ../feats/yaw_fused2 --base ../subs/sub_v39.csv --skip_ids ../subs/sub_heldout_align_v39.csv --config ../feats/salign_val_best.json --out ../subs/sub_seen_align_v40.csv < /dev/null
python - << 'EOF'
import pandas as pd
s = pd.read_csv("../subs/sub_v39.csv", encoding="utf-8").set_index("clip_id")
h = pd.read_csv("../subs/sub_seen_align_v40.csv", encoding="utf-8").set_index("clip_id")
s.loc[h.index, h.columns] = h.values
s.reset_index().to_csv("../subs/sub_v40.csv", index=False, encoding="utf-8")
print(f"[v40] sub_v40.csv: {len(s)} rows, {len(h)} seen rows replaced")
EOF
echo "[v40] done"
EOP
