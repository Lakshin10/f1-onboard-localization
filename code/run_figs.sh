#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_figs
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Report figures -> /scratch/ln2614/f1/report_figs/*.png (prints one line per finished figure)
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=4
cd /scratch/ln2614/f1/code
python -u make_figs.py --data_dir ../data --out ../report_figs < /dev/null
cd /scratch/ln2614/f1 && rm -f report_figs.zip && python -c "import shutil; shutil.make_archive('report_figs', 'zip', 'report_figs')" && ls -la report_figs report_figs.zip
EOP
