#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_frames
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Frame extraction for the A100 fine-tune. Env: SPLIT (train|validation) SHARD NSH
{ echo "export SPLIT=${SPLIT:-train} SHARD=${SHARD:-0} NSH=${NSH:-8}"; cat << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
python -u extract_frames.py --data_dir ../data --split $SPLIT --shard $SHARD --nshards $NSH --workers 22 --out ../feats/frames/${SPLIT}_s${SHARD}of${NSH}.npz
EOP
} | /scratch/ln2614/f1/ctr.sh
