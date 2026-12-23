#!/bin/bash
#SBATCH --job-name=f1_priors
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
python -u build_priors.py --data_dir ../data --out ../feats/priors_full.pkl
python -u build_priors.py --data_dir ../data --out ../feats/priors_val.pkl --exclude_clips ../data/val_ids.txt --holdout_tracks 2025_hungarian,2025_canadian,2025_austrian
EOP
