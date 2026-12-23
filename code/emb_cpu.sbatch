#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_embcpu
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
/scratch/ln2614/f1/ctr.sh << EOP
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:\$PYTHONPATH
export TORCH_HOME=/scratch/ln2614/f1/torch_cache
cd /scratch/ln2614/f1/code
python -u embed.py --data_dir ../data --split $SPLIT --shard $SHARD --nshards $NSH --model hub:dinov2_vits14 --fps 1 --width 518 --height 98 --workers 6 --threads 18 --out ../feats/emb_cpu_${SPLIT}_s${SHARD}of${NSH}.npz
EOP
