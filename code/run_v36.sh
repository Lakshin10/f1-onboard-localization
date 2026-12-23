#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v36
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v36 (CPU): unseen-circuit branch.
#  1. diag_clusters.py: label-free diagnosis of the test clusters (speed level, appearance affinity, coverage, per-clip map preference)
#  2. bank_align.py eval on the leave-3-circuits-out simulation: learned-distance alignment to a test-clip bank
#     (grid w_app 0/2/5/10 x delta 5/20, 4 curriculum rounds, align/avg), starting from the v29 held-out rows (fsF_bank)
#  3. if the best beats the input by >= +0.005 weighted AND every circuit improves: test -> sub_v36 (v33b seen rows)
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
TT=2025_dutch,2025_miami,2025_são_paulo
echo "===== 1. test-cluster diagnosis ====="
python -u diag_clusters.py --tag v29 --ho_csv ../subs/sub_heldout_bank_v33b.csv < /dev/null
echo "===== 2. bank alignment on the held-out simulation ====="
python -u bank_align.py --mode eval --priors ../feats/priors_val.pkl --emb "../feats/emb_cpu_train_s*of4.npz" --yaw_dir ../feats/yaw_mix3_h --base ../feats/fsF_bank.csv --tracks $H --w_apps 0,2,5,10 --deltas 5,20 --workers 7 --out ../feats/fsK_align.csv < /dev/null
GO=$(python -c "
import json; b = json.load(open('../feats/fsK_align_best.json')); print(1 if b['score_w'] - b['input_w'] >= 0.005 else 0)")
if [ "$GO" != "1" ]; then echo "[v36] alignment did not beat the input by +0.005 weighted -> no test run"; echo "[v36] done"; exit 0; fi
echo "===== 3. test -> sub_v36 ====="
python -u bank_align.py --mode test --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/yaw_mix3 --base ../subs/sub_heldout_bank_v33b.csv --tracks $TT --config ../feats/fsK_align_best.json --out ../subs/sub_heldout_align_v36.csv < /dev/null
python - << 'EOF'
import pandas as pd
s = pd.read_csv("../subs/sub_v33b.csv", encoding="utf-8").set_index("clip_id")
h = pd.read_csv("../subs/sub_heldout_align_v36.csv", encoding="utf-8").set_index("clip_id")
s.loc[h.index, h.columns] = h.values
s.reset_index().to_csv("../subs/sub_v36.csv", index=False, encoding="utf-8")
print(f"[v36] sub_v36.csv: {len(s)} rows, {len(h)} held-out rows replaced")
EOF
echo "[v36] done"
EOP
