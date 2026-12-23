#!/bin/bash
#SBATCH --job-name=f1_heldout
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=20G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --yaw_dir ../feats/yaw --calib ../feats/calib.json --out ../subs/sub_heldout.csv --workers 22 --restrict_tracks 2025_dutch,2025_miami,2025_são_paulo
EOP
