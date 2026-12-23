#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v52s
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v52s (A100): yaw self-training (yaw_selftrain.py), flow + audio sequence model (wide, mirror), 3 seeds x 25 epochs.
#  sim: pseudo labels from the v51a-setting simulation rows (fsV_v0.5_h3.csv) on Hungary/Canada/Austria
/scratch/ln2614/f1/ctr_gpu.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
python -u yaw_selftrain.py --mode sim --priors ../feats/priors_val.pkl --pseudo_rows ../feats/fsV_v0.5_h3.csv --speed_dir ../feats/yaw_mix3_h --cur_yaw ../feats/yaw_mix3_h --holdout_tracks 2025_hungarian,2025_canadian,2025_austrian --out_dir ../feats/yaw_st_h --seeds 0,1,2 --epochs 25 --threads 12 < /dev/null
echo "[v52s] done"
EOP
