#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_seen6
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Seen circuits: retrieval + learned yaw + learned speed (ideas A + D) -> submission v6 (held-out rows from v4).
YAWDIR=${YAWDIR:-../feats/yaw_learned}
CALIB=${CALIB:-../feats/calib_learned.json}
/scratch/ln2614/f1/ctr.sh << EOP
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:\$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
THR=\$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['share'])")
GAIN=\$(python -c "import json; print(json.load(open('$CALIB'))['gain'])")
echo "share thr \$THR  yaw $YAWDIR  gain \$GAIN"
python -u refine_seen.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --pred_csv ../feats/ret_cpu3_val.csv --diag_csv ../feats/ret_cpu3_val_diag.csv --share_thr \$THR --yaw_dir $YAWDIR --gain \$GAIN --exclude_tracks 2025_hungarian,2025_canadian,2025_austrian --out ../feats/seen_val.csv
python -u refine_seen.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --pred_csv ../subs/sub_retrieval_cpu_v4.csv --diag_csv ../subs/sub_retrieval_cpu_v4_diag.csv --share_thr \$THR --yaw_dir $YAWDIR --gain \$GAIN --config ../feats/seen_val_config.json --out ../subs/sub_v6_seen.csv
EOP
