#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_seqa
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# More audio+flow speed models for an ensemble. Env: CFG (wide|deep|base), SEED, OUT (dir name)
{ echo "export CFG=${CFG:-wide} SEED=${SEED:-1} OUT=${OUT:-yaw_seq_a2}"; cat << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
echo "[seqa] config $CFG seed $SEED -> ../feats/$OUT"
python -u learn_seq.py --data_dir ../data --feat_train_dir ../feats/flowfeat/train --feat_test_dir ../feats/flowfeat/validation --audio_dir ../feats/audiofeat/train --audio_test_dir ../feats/audiofeat/validation --val_ids ../data/val_grp_ids.txt --holdout_tracks 2025_hungarian,2025_canadian,2025_austrian --out_dir ../feats/$OUT --epochs 60 --configs $CFG --seed $SEED --threads 12 --write_holdout_all --mirror
echo "(first audio model yaw_seq_a: seen dist_rel 0.024 / held-out 0.037)"
EOP
} | /scratch/ln2614/f1/ctr_gpu.sh
