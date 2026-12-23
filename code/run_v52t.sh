#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v52t
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v52t (A100): yaw self-training (yaw_selftrain.py), flow + audio sequence model (wide, mirror), 3 seeds x 25 epochs.
#  test: pseudo labels from the final_v43_v51a unseen rows (sub_heldout_v51a.csv)
/scratch/ln2614/f1/ctr_gpu.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
python -u yaw_selftrain.py --mode test --priors ../feats/priors_full.pkl --pseudo_rows ../subs/sub_heldout_v51a.csv --speed_dir ../feats/yaw_mix3 --cur_yaw ../feats/yaw_mix3 --predict_ids ../feats/ho_v15_test_unknown.txt --out_dir ../feats/yaw_st --seeds 0,1,2 --epochs 25 --threads 12 < /dev/null
echo "[v52t] done"
EOP
