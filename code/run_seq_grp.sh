#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_seqg
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=07:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Sequence model selected on the GROUPED split (other sessions); env MIRROR=1 adds left-right
# mirror augmentation. Output ../feats/yaw_seq_g$MIRROR (grouped-val + held-out-all + test files).
{ echo "export MIRROR=${MIRROR:-0}"; cat << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
MF=""; [ "$MIRROR" = "1" ] && MF="--mirror"
echo "[seqg] mirror=$MIRROR"
python -u learn_seq.py --data_dir ../data --feat_train_dir ../feats/flowfeat/train --feat_test_dir ../feats/flowfeat/validation --val_ids ../data/val_grp_ids.txt --holdout_tracks 2025_hungarian,2025_canadian,2025_austrian --out_dir ../feats/yaw_seq_g$MIRROR --epochs 60 --configs wide --seed 0 --threads 24 --write_holdout_all $MF
EOP
} | /scratch/ln2614/f1/ctr.sh
