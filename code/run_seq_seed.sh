#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_seqs
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=07:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# One more sequence model for the ensemble: env CFG (wide|deep|base) and SEED.
# Eval model -> validation + all clips of the 3 sim held-out circuits; refit -> test clips.
# Output ../feats/yaw_seq_s$SEED
{ echo "export CFG=${CFG:-wide} SEED=${SEED:-1}"; cat << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
echo "[seqs] config $CFG seed $SEED"
python -u learn_seq.py --data_dir ../data --feat_train_dir ../feats/flowfeat/train --feat_test_dir ../feats/flowfeat/validation --val_ids ../data/val_ids.txt --holdout_tracks 2025_hungarian,2025_canadian,2025_austrian --out_dir ../feats/yaw_seq_s$SEED --epochs 60 --configs $CFG --seed $SEED --threads 24 --write_holdout_all
EOP
} | /scratch/ln2614/f1/ctr.sh
