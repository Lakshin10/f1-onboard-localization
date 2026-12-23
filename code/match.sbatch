#!/bin/bash
#SBATCH --job-name=f1_match
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
python -u match.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --yaw_dir ../feats/yaw --ids ../data/val_ids.txt --out ../feats/pred_val.csv --calib_out ../feats/calib.json --workers 22
python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --yaw_dir ../feats/yaw --calib ../feats/calib.json --out ../subs/sub_baseline_v1.csv --workers 22
EOP
