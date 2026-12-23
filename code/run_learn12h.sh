#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_learn12h
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Same as f1_learn12, but also writes yaw/speed for ALL training clips of the 3 simulated
# held-out circuits (never used for fitting) -> full-circuit simulation (run_fullsim.sh).
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
python -u learn_yaw.py --data_dir ../data --feat_train_dir ../feats/flowfeat/train --val_ids ../data/val_ids.txt --holdout_tracks 2025_hungarian,2025_canadian,2025_austrian --out_dir ../feats/yaw_learned12h --ctx 12 --max_rows 700000 --write_holdout_all --no_test
EOP
