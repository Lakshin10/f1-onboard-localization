#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_rl
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=22G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Path points on the racing line (from training telemetry) instead of the centreline.
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
python -u racing_line.py --mode eval --data_dir ../data --priors ../feats/priors_full.pkl --pred ../feats/ret_joint_val.csv < /dev/null
python -u racing_line.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --sub ../subs/sub_v22_w0.5.csv --heldout_csv ../subs/sub_heldout_bank_v19.csv --out ../subs/sub_v25.csv < /dev/null
echo "[rl] done"
EOP
