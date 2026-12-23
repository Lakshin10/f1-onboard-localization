#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_da3
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Depth Anything 3 camera-pose yaw (A100).
#  1. probe: 150 held-out-simulation clips x 3 configs (top 60% crop | full frame | top 60% + ray pose)
#     -> heading error vs telemetry, next to our 6-model yaw (yaw_mix3_h)
#  2. best config on ALL held-out-simulation clips (for the matcher simulation)
#  3. best config on the test clips of the unseen circuits (for a submission)
/scratch/ln2614/f1/ctr_gpu.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/da3lib:/scratch/ln2614/f1/pylibs:$PYTHONPATH
export HF_HUB_OFFLINE=1
cd /scratch/ln2614/f1/code
set -e
nvidia-smi --query-gpu=name,memory.total --format=csv
M=/scratch/ln2614/f1/hf/DA3-LARGE-1.1
O=../feats/da3
echo "===== 1. probe ====="
python -u da3_probe.py --data_dir ../data --ids ../feats/fs14_unknown.txt --n 150 --model $M --configs c60,c100,c60ray --ours ../feats/yaw_mix3_h --out_dir $O
cp $O/fit.json $O/fit_probe.json
B=$(python -c "import json; f=json.load(open('$O/fit_probe.json')); print(min(f, key=lambda g: f[g]['DA3 (fitted gain)'][0]))")
echo "[da3] best config: $B"
echo "===== 2. $B on all held-out-simulation clips ====="
python -u da3_probe.py --data_dir ../data --ids ../feats/fs14_unknown.txt --n 0 --model $M --configs $B --ours ../feats/yaw_mix3_h --out_dir $O
cp $O/fit.json $O/fit_all.json
echo "===== 3. $B on the test clips of the unseen circuits ====="
python -u da3_probe.py --data_dir ../data --ids ../feats/ho_v15_test_unknown.txt --n 0 --model $M --configs $B --ours ../feats/yaw_mix3 --out_dir ${O}_test --sign_from $O/fit_all.json
echo "[da3] done"
EOP
