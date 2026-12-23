#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v49
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v49 (CPU, after all overnight jobs): collect v44-v50, write subs/final_<seen>_<unseen>.csv and the summary.
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
python -u final_assemble.py < /dev/null
echo "[v49] done"
EOP
