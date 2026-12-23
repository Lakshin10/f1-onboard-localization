#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_emb2
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Idea C: CPU embeddings with configurable model/fps. Env: TAG MODEL FPS SPLIT SHARD NSH
/scratch/ln2614/f1/ctr.sh << EOP
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:\$PYTHONPATH
export TORCH_HOME=/scratch/ln2614/f1/torch_cache
cd /scratch/ln2614/f1/code
echo "TAG=$TAG MODEL=$MODEL FPS=$FPS SPLIT=$SPLIT SHARD=$SHARD/$NSH"
python -u embed.py --data_dir ../data --split $SPLIT --shard $SHARD --nshards $NSH --model $MODEL --fps $FPS --width 518 --height 98 --workers 6 --threads 18 --out ../feats/emb_${TAG}_${SPLIT}_s${SHARD}of${NSH}.npz
EOP
