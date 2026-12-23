#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v58
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v58 (CPU): same-lap linking among unlabelled clips + consensus trajectory per linked group (tlink.py).
#  1. 50 fps thumbnails of the TEST clips -> feats/thumbs_t50
#  2. eval-seen (grouped-validation clips linked among themselves) and eval-unseen (simulation circuits linked among
#     themselves): variants ends/path x agreement 30/60 m
#  3. best variant per branch if it gains >= +0.001 on all its clips -> test on final_v56b -> subs/final_v58.csv
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
echo "===== 1. 50 fps test thumbnails ====="
python -u thumbs_all.py --data_dir ../data --out_dir ../feats/thumbs_t50 --only test --test_step 1 --workers 22 < /dev/null
echo "===== 2a. eval: seen (grouped validation, linked among themselves) ====="
python -u tlink.py --mode eval-seen --rows ../feats/salign3_val_rows.csv --yaw_dir ../feats/yaw_aens --thumb_dir ../feats/thumbs --res_out ../feats/tlink_seen.json < /dev/null
echo "===== 2b. eval: unseen simulation (linked among themselves) ====="
python -u tlink.py --mode eval-unseen --rows ../feats/fsV53_sim.csv --yaw_dir ../feats/yaw_stnm_h --thumb_dir ../feats/thumbs --res_out ../feats/tlink_unseen.json < /dev/null
RULE=$(python -c "
import json
out = []
for f in ('../feats/tlink_seen.json', '../feats/tlink_unseen.json'):
    r = json.load(open(f)); k = max(r, key=r.get)
    out.append(k if r[k] >= 0.001 else 'none')
print(','.join(out))")
echo "[v58] rule (seen,unseen): $RULE"
if [ "$RULE" = "none,none" ]; then echo "[v58] no gain -> final_v58 not written"; echo "[v58] done"; exit 0; fi
BASE=../subs/final_v56b.csv; [ -f $BASE ] || BASE=../subs/final_v56.csv
echo "===== 3. test on $BASE ====="
python -u tlink.py --mode test --rows $BASE --yaw_dir ../feats/yaw_fused2,../feats/yaw_stnm --thumb_dir ../feats/thumbs_t50 --rule $RULE --out ../subs/final_v58.csv < /dev/null
echo "[v58] done"
EOP
