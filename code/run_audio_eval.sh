#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_aud
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Audio at scale (1500 validation clips): pitch tracks, audio relative speed, path-point oracle
# (profile vs flow vs audio vs TRUE speed), gear-line histogram, lag. Then straights vs corners.
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
python -u audio_eval.py --data_dir ../data --priors ../feats/priors_full.pkl --pred ../feats/ret_joint_val.csv --yaw_dir ../feats/yaw_ens --n 1500 --workers 22
echo "===== straights vs corners ====="
python -u straights_check.py --priors ../feats/priors_full.pkl --scores seen_frozen_random:../feats/ret_joint_val_scores.csv,seen_finetuned_grouped:../feats/ret_grp_ft_val_scores.csv,heldout_fullsim:../feats/fsR15_cluster_scores.csv 2>&1 | tail -40
echo "[aud] done"
EOP
