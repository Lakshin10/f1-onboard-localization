#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v59t
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v59t (CPU): car/helmet crops of every clip (middle frame) -> feats/team_crops.npz (used by v59g on the A100)
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
python -u team_clusters.py --stage crops --data_dir ../data --workers 22 --crops ../feats/team_crops.npz < /dev/null
EOP
