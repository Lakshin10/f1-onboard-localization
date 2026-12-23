#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_ftL
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Bigger backbone: DINOv2-L fine-tune on the GROUPED split (same recipe as f1_ft, 6000 steps), so it
# compares directly with ViT-B (grouped recall@1 0.895, joint score 0.8715).
/scratch/ln2614/f1/ctr_gpu.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
nvidia-smi --query-gpu=name,memory.total --format=csv
H=2025_hungarian,2025_canadian,2025_austrian
python -u finetune_dino.py --data_dir ../data --priors ../feats/priors_val.pkl --val_ids ../data/val_grp_ids.txt --arch dinov2_vitl14 --unfreeze 4 --steps 6000 --P 48 --K 4 --eval_every 1500 --workers 10 --tag ftL
python -u retrieve.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --bank ../feats/emb_ftL_train.npz --ids ../data/val_grp_ids.txt --exclude_bank_tracks $H --end_mode joint --out ../feats/ret_grp_ftL_val.csv | grep -E "end_mode=joint|best unknown|SCORE  plain" | head -4
echo "(ViT-B on the same split: recall@1 0.895, joint score 0.8715)"
echo "[ftL] done"
EOP
