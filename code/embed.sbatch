#!/bin/bash
#SBATCH --job-name=f1_embed
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
/scratch/ln2614/f1/ctr_gpu.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export TORCH_HOME=/scratch/ln2614/f1/torch_cache
cd /scratch/ln2614/f1/code
nvidia-smi --query-gpu=name,memory.total --format=csv
python -u embed.py --data_dir ../data --split validation --out ../feats/emb_validation.npz --workers 10
python -u embed.py --data_dir ../data --split train --out ../feats/emb_train.npz --workers 10
EOP
