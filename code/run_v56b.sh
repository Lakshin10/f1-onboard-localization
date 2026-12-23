#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v56b
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v56b (CPU, after v56; thumbnails reused): EFM with a 'hybrid' option per bucket - for clips where the same-lap match
#  covers only one end, keep the exact covered end + the EFM path, and take the uncovered end from the current rows.
#  -> feats/efm_rule_b.json, subs/final_v56b.csv (on top of final_v55)
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
echo "===== EFM (full / hybrid) on the grouped validation split ====="
python -u efm.py --mode eval --rows ../feats/salign3_val_rows.csv --yaw_dir ../feats/yaw_aens --workers 22 --rule_out ../feats/efm_rule_b.json --out ../feats/efm_val_b.csv < /dev/null 2>&1 | grep --line-buffered -v "RuntimeWarning\|nanmedian"
echo "===== EFM on test ====="
python -u efm.py --mode test --rows ../subs/final_v55.csv --yaw_dir ../feats/yaw_fused2 --workers 22 --rule ../feats/efm_rule_b.json --out ../subs/final_v56b.csv < /dev/null 2>&1 | grep --line-buffered -v "RuntimeWarning\|nanmedian"
echo "[v56b] done"
EOP
