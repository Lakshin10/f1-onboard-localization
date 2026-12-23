#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_ss16
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
python -u speed_span.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --pred ../feats/ret_joint_val.csv --yaw_dir ../feats/yaw_ens --out ../feats/ss_seen_ens.csv --label "seen circuits, ensemble speed"
echo '{"w": 0.0, "path": "profile"}' > ../feats/ss_off.json
python -u speed_span.py --mode test --priors ../feats/priors_full.pkl --pred ../subs/sub_v15.csv --yaw_dir ../feats/yaw_ens --seen_cfg ../feats/ss_seen_ens_best.json --heldout_cfg ../feats/ss_off.json --heldout_csv ../subs/sub_heldout_cluster_v15.csv --out ../subs/sub_v16.csv
echo "[v16] done"
EOP
