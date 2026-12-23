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
# Sequence model with AUDIO + optical-flow inputs, trained on telemetry speed/yaw, selected on the
# grouped (other-session) split, mirror augmentation; same setup as yaw_seq_g1 (flow only) so the
# validation tables compare directly. -> ../feats/yaw_seq_a (grouped-val + held-out-all + test files)
/scratch/ln2614/f1/ctr_gpu.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
nvidia-smi --query-gpu=name --format=csv
python -u learn_seq.py --data_dir ../data --feat_train_dir ../feats/flowfeat/train --feat_test_dir ../feats/flowfeat/validation --audio_dir ../feats/audiofeat/train --audio_test_dir ../feats/audiofeat/validation --val_ids ../data/val_grp_ids.txt --holdout_tracks 2025_hungarian,2025_canadian,2025_austrian --out_dir ../feats/yaw_seq_a --epochs 60 --configs wide --seed 0 --threads 12 --write_holdout_all --mirror
echo "(flow only, same split: yaw_seq_g1  seen dist_rel 0.041 / held-out 0.076; heading 6.12 / 6.96 deg)"
EOP
