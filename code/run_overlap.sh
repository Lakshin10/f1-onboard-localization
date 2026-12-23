#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_overlap
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# overlap_check.py: share of clips overlapping a SAME-LAP clip with a different cut point (labels + telemetry only)
#  across train and test? Label structure + first/last-frame thumbnails + nearest-neighbour links.
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
python -u overlap_check.py --data_dir ../data --workers 20 < /dev/null
EOP
