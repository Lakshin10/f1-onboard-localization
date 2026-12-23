#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_seq
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Overnight: dilated 1-D CNN over whole clips for per-step yaw + speed (learn_seq.py).
# 4 configs x 60 epochs on the eval split, best one refitted on all clips -> feats/yaw_seq.
# Queue run_v8.sh with TAG=v9 YAW=../feats/yaw_seq after it (afterok) to get subs/sub_v9.csv.
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
python -u learn_seq.py --data_dir ../data --feat_train_dir ../feats/flowfeat/train --feat_test_dir ../feats/flowfeat/validation --val_ids ../data/val_ids.txt --holdout_tracks 2025_hungarian,2025_canadian,2025_austrian --out_dir ../feats/yaw_seq --epochs 60 --configs base,wide,nohead,deep --threads 24
EOP
