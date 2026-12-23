#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v59g
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v59g (A100): team-aware audio speed models. 1. car-appearance clusters (team_clusters.py, k=20) -> feats/team_k20.csv
#  2. three audio+flow sequence models with the cluster one-hot (same protocol as yaw_seq_a/a2/a3: grouped val,
#     Hungary/Canada/Austria held out, all held-out clips written, refit + test) -> feats/yaw_tm_a1..a3
#  compare dist_rel with the current audio models: seen 0.024-0.025 / held-out 0.033-0.037
/scratch/ln2614/f1/ctr_gpu.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
echo "===== 1. car-appearance clusters ====="
[ -f ../feats/team_k20.csv ] || timeout 60m python -u team_clusters.py --stage embed --crops ../feats/team_crops.npz --data_dir ../data --k 20 --workers 12 --out ../feats/team_k20.csv < /dev/null 2>&1 | grep --line-buffered -v "xFormers\|warnings.warn"
[ -f ../feats/team_k20.csv ] || { echo "[v59g] team clusters failed"; exit 1; }
for M in "wide 1 yaw_tm_a1" "deep 2 yaw_tm_a2" "wide 3 yaw_tm_a3"; do
  set -- $M
  echo "===== 2. audio model $3 (config $1, seed $2) ====="
  python -u learn_seq.py --data_dir ../data --feat_train_dir ../feats/flowfeat/train --feat_test_dir ../feats/flowfeat/validation --audio_dir ../feats/audiofeat/train --audio_test_dir ../feats/audiofeat/validation --team_csv ../feats/team_k20.csv --val_ids ../data/val_grp_ids.txt --holdout_tracks 2025_hungarian,2025_canadian,2025_austrian --out_dir ../feats/$3 --epochs 60 --configs $1 --seed $2 --threads 12 --write_holdout_all --mirror < /dev/null | grep --line-buffered -E "team|train clips|best epoch|dist_rel|seen|held-out|config|wrote|refit|done|^ *[a-z]"
done
echo "[v59g] done"
EOP
