#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_seqh
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Sequence model (wide config only) trained without the 3 simulated held-out circuits, writing
# yaw/speed for ALL their training clips -> feats/yaw_seq_h (full-circuit simulation with the
# best yaw). No test refit (test files already in feats/yaw_seq).
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
python -u learn_seq.py --data_dir ../data --feat_train_dir ../feats/flowfeat/train --val_ids ../data/val_ids.txt --holdout_tracks 2025_hungarian,2025_canadian,2025_austrian --out_dir ../feats/yaw_seq_h --epochs 60 --configs wide --threads 24 --write_holdout_all --no_test
EOP
