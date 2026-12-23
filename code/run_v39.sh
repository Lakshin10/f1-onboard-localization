#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v39
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v39 (CPU): push the bank alignment further (v38: w_app 10 = largest tried, round 4 = last round, both still improving).
#   grid: appearance weight 10 / 15 / 20 / 30 x 6 rounds (admit 30/50/70/90/100/100 %), from the v38 wider-range rows
#   test only if the best beats v38's 0.8729 weighted by >= 0.002 -> sub_v39
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
TT=2025_dutch,2025_miami,2025_são_paulo
echo "===== 1. simulation: alignment grid ====="
python -u bank_align.py --mode eval --priors ../feats/priors_val.pkl --emb "../feats/emb_cpu_train_s*of4.npz" --yaw_dir ../feats/yaw_mix3_h --base ../feats/fsM_bank.csv --tracks $H --w_apps 10,15,20,30 --deltas 5 --admit 0.3,0.5,0.7,0.9,1.0,1.0 --workers 4 --out ../feats/fsP_align.csv < /dev/null | grep -E "^\s+run|^\s*input|_align |best" | head -16
GO=$(python -c "import json; b = json.load(open('../feats/fsP_align_best.json')); print(1 if b['score_w'] >= 0.8729 + 0.002 else 0)")
if [ "$GO" != "1" ]; then echo "[v39] no gain over v38 (0.8729) -> keep v38"; echo "[v39] done"; exit 0; fi
echo "===== 2. test -> sub_v39 ====="
python -u bank_align.py --mode test --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/yaw_mix3 --base ../subs/ho_base_v38.csv --tracks $TT --config ../feats/fsP_align_best.json --out ../subs/sub_heldout_align_v39.csv < /dev/null
python - << 'EOF'
import pandas as pd
s = pd.read_csv("../subs/sub_v33b.csv", encoding="utf-8").set_index("clip_id")
h = pd.read_csv("../subs/sub_heldout_align_v39.csv", encoding="utf-8").set_index("clip_id")
s.loc[h.index, h.columns] = h.values
s.reset_index().to_csv("../subs/sub_v39.csv", index=False, encoding="utf-8")
v38 = pd.read_csv("../subs/sub_v38.csv", encoding="utf-8").set_index("clip_id").reindex(h.index)
print(f"[v39] sub_v39.csv written; vs v38: start moved > 0.005 lap {(abs(v38.fraction_start - h.fraction_start) > 0.005).sum()} of {len(h)}")
EOF
echo "[v39] done"
EOP
