#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_links2
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=12
#SBATCH --mem=22G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# clip_links2.py: exact shared-frame links (same last frame = same source window) calibrated on labelled same-end train pairs;
#  across train and test? Label structure + first/last-frame thumbnails + nearest-neighbour links.
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12
cd /scratch/ln2614/f1/code
python -u clip_links2.py --data_dir ../data --sub ../subs/final_v43_v53.csv < /dev/null
EOP
