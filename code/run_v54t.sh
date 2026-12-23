#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v54t
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v54t (A100): yaw self-training ROUND 2 - pseudo labels from the v53 rows (round-1 yaw + fusion), filter vs the round-1 yaw.
/scratch/ln2614/f1/ctr_gpu.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
python -u yaw_selftrain.py --mode test --priors ../feats/priors_full.pkl --pseudo_rows ../subs/sub_heldout_v53.csv --speed_dir ../feats/yaw_mix3 --cur_yaw ../feats/yaw_stnm --predict_ids ../feats/ho_v15_test_unknown.txt --out_dir ../feats/yaw_st2 --seeds 0,1,2 --epochs 25 --threads 12 < /dev/null
echo "[v54t] done"
EOP
