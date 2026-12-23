#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v56
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v56 (CPU): exact frame matching (EFM) to same-lap training clips.
#  1. thumbs_all.py: 40x15 scenery thumbnails of every frame (train 50 fps, test 10 fps) -> feats/thumbs/
#  2. efm.py eval on the grouped-validation clips (pool = all other training clips): EFM rows vs current rows per
#     coverage bucket -> feats/efm_rule.json
#  3. efm.py test on the seen-routed test clips of final_v55 with that rule -> subs/final_v56.csv
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
echo "===== 1. thumbnails ====="
python -u thumbs_all.py --data_dir ../data --out_dir ../feats/thumbs --workers 22 < /dev/null
echo "===== 2. EFM on the grouped validation split ====="
python -u efm.py --mode eval --rows ../feats/salign3_val_rows.csv --yaw_dir ../feats/yaw_aens --workers 22 --rule_out ../feats/efm_rule.json --out ../feats/efm_val.csv < /dev/null
GO=$(python -c "import json; r = json.load(open('../feats/efm_rule.json'))['rule']; print(1 if any(r.values()) else 0)")
if [ "$GO" != "1" ]; then echo "[v56] EFM does not beat the current rows in any bucket -> final_v56 not written"; echo "[v56] done"; exit 0; fi
echo "===== 3. EFM on test ====="
python -u efm.py --mode test --rows ../subs/final_v55.csv --yaw_dir ../feats/yaw_fused2 --workers 22 --rule ../feats/efm_rule.json --out ../subs/final_v56.csv < /dev/null
echo "[v56] done"
EOP
