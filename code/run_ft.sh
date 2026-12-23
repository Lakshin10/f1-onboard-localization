#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_ft
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Day 2 (A100): fine-tune DINOv2-B as a cross-session place descriptor, embed everything,
# evaluate retrieval on the grouped split, and build sub_v20 (new seen rows + v19 held-out rows).
/scratch/ln2614/f1/ctr_gpu.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
nvidia-smi --query-gpu=name,memory.total --format=csv
H=2025_hungarian,2025_canadian,2025_austrian
echo "===== frames: extract any shard the CPU jobs have not written yet ====="
mkdir -p ../feats/frames
for SP in train:8 validation:4; do
  SPL=${SP%%:*}; N=${SP#*:}
  for S in $(seq 0 $((N - 1))); do
    F=../feats/frames/${SPL}_s${S}of${N}.npz
    if [ -f $F ]; then echo "[frames] $F exists"; else python -u extract_frames.py --data_dir ../data --split $SPL --shard $S --nshards $N --workers 11 --out $F | tail -1; fi
  done
done
python -u finetune_dino.py --data_dir ../data --priors ../feats/priors_val.pkl --val_ids ../data/val_grp_ids.txt --arch dinov2_vitb14 --unfreeze 4 --steps 4000 --P 64 --K 4 --eval_every 1000 --workers 10 --tag ft
echo "===== retrieval on the grouped split with the fine-tuned descriptor ====="
python -u retrieve.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --bank ../feats/emb_ft_train.npz --ids ../data/val_grp_ids.txt --exclude_bank_tracks $H --end_mode joint --out ../feats/ret_grp_ft_val.csv | grep -E "end_mode=joint|SCORE  plain|track accuracy" | head -4
echo "(frozen descriptor on the same split: ret_grp_val in the f1_day1 log)"
echo "===== test: seen rows from the fine-tuned descriptor, held-out rows from v19 ====="
THR=$(python -c "import json; print(json.load(open('../feats/ret_grp_ft_val_thr.json'))['share'])")
python -u retrieve.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --bank ../feats/emb_ft_train.npz --query ../feats/emb_ft_validation.npz --unknown_rule share --unknown_thr $THR --end_mode joint --out ../subs/ret_ft_test.csv | tail -2
python - << 'EOF'
import pandas as pd
new = pd.read_csv("../subs/ret_ft_test.csv", encoding="utf-8").set_index("clip_id")
old = pd.read_csv("../subs/tmp_v19.csv", encoding="utf-8").set_index("clip_id")
ho = set(pd.read_csv("../subs/sub_heldout_bank_v19.csv").clip_id)
out = old.copy(); seen = [c for c in old.index if c not in ho]
out.loc[seen] = new.loc[seen, out.columns].values
out.reset_index().to_csv("../subs/tmp_v20.csv", index=False, encoding="utf-8")
print(f"[v20] {len(seen)} seen rows from the fine-tuned descriptor, {len(ho)} held-out rows kept from v19")
EOF
python -u speed_span.py --mode test --priors ../feats/priors_full.pkl --pred ../subs/tmp_v20.csv --yaw_dir ../feats/yaw_ens --seen_cfg ../feats/ss_w0.75.json --heldout_cfg ../feats/ss_off.json --heldout_csv ../subs/sub_heldout_bank_v19.csv --out ../subs/sub_v20.csv | tail -1
echo "[ft] done"
EOP
