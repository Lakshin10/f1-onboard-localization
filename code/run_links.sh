#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_links
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# clip_links.py: are clips cut from the same continuous videos (consecutive / same start / same end), within and
#  across train and test? Label structure + first/last-frame thumbnails + nearest-neighbour links.
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
python -u clip_links.py --data_dir ../data --workers 22 < /dev/null
EOP
