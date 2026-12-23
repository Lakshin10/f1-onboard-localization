#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_learn
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
python -u learn_yaw.py --data_dir ../data --feat_train_dir ../feats/flowfeat/train --feat_test_dir ../feats/flowfeat/validation --val_ids ../data/val_ids.txt --holdout_tracks 2025_hungarian,2025_canadian,2025_austrian --out_dir ../feats/yaw_learned
python -u match.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --yaw_dir ../feats/yaw_learned --ids ../data/val_ids.txt --out ../feats/pred_val_learned.csv --calib_out ../feats/calib_learned.json --workers 22
python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --yaw_dir ../feats/yaw_learned --calib ../feats/calib_learned.json --out ../subs/sub_heldout_learned.csv --workers 22 --restrict_tracks 2025_dutch,2025_miami,2025_são_paulo
EOP
