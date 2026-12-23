#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v57
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v57 (CPU, after v56): dense alignment against MANY other laps (dtw_align.py: SeqSLAM thumbnails + local DTW,
#  median over reference laps). 1. variants int / grad / both on 1500 grouped-validation clips, rule per
#  (refs, coverage) bucket -> feats/dtw_rule.json. 2. test on top of final_v56 (or final_v55), skipping clips efm or
#  the shared-end rule already fixed -> subs/final_v57.csv
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
echo "===== 1. variants on the grouped validation split ====="
python -u dtw_align.py --mode eval --rows ../feats/salign3_val_rows.csv --yaw_dir ../feats/yaw_aens --workers 22 --rule_out ../feats/dtw_rule.json --out ../feats/dtw_val.csv < /dev/null
GO=$(python -c "import json; r = json.load(open('../feats/dtw_rule.json')); print(1 if r['gain'] > 0.001 and any(r['rule'].values()) else 0)")
if [ "$GO" != "1" ]; then echo "[v57] no gain on validation -> final_v57 not written"; echo "[v57] done"; exit 0; fi
BASE=../subs/final_v55.csv; SKIP=""
if [ -f ../subs/final_v56.csv ]; then BASE=../subs/final_v56.csv; SKIP="--skip_from ../subs/final_v55.csv:../subs/final_v56.csv"; fi
if [ -f ../subs/final_v56b.csv ]; then BASE=../subs/final_v56b.csv; SKIP="--skip_from ../subs/final_v55.csv:../subs/final_v56b.csv"; fi
echo "===== 2. test on $BASE ====="
python -u dtw_align.py --mode test --rows $BASE $SKIP --yaw_dir ../feats/yaw_fused2 --workers 22 --rule ../feats/dtw_rule.json --out ../subs/final_v57.csv < /dev/null
echo "[v57] done"
EOP
