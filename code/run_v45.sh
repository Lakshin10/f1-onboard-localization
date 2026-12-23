#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v45
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v45 (CPU): SEEN rows. (1) the v43 best setting (w320 d100 p1 x2 hyb, span blend 0.5; grouped 0.8623) on test ->
#  sub_seen_align_v43.csv, sub_v45a.csv (= sub_v42 with these seen rows; unseen = v39) - the clean public probe.
#  (2) cost-term grid at w320 d100 p0.7 x1: speed weight 0.5/1/2 x heading sigma 2/3/4.5 x kappa sigma
#  0.02/0.035/0.06 x hyb/align x span blend 0.5/0.75 x path blend 0/0.5. If the best beats 0.8623 by >= 0.001 ->
#  test -> sub_seen_align_v45.csv, sub_v45b.csv. Writes feats/seen_pick.json.
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
H=2025_hungarian,2025_canadian,2025_austrian
TT=2025_dutch,2025_miami,2025_são_paulo
echo "===== 1. v43 setting on test ====="
python -u seen_align3.py --mode test --priors ../feats/priors_full.pkl --bank ../feats/emb_ftall_train.npz --query ../feats/emb_ftall_validation.npz --yaw_dir ../feats/yaw_fused2 --base ../subs/sub_v39.csv --skip_ids ../subs/sub_heldout_align_v39.csv --config ../feats/salign3_val_best.json --out ../subs/sub_seen_align_v43.csv < /dev/null | grep --line-buffered -vE "cfg"
python - << 'EOF'
import pandas as pd
s = pd.read_csv("../subs/sub_v42.csv", encoding="utf-8").set_index("clip_id")
h = pd.read_csv("../subs/sub_seen_align_v43.csv", encoding="utf-8").set_index("clip_id")
s.loc[h.index, h.columns] = h.values
s.reset_index().to_csv("../subs/sub_v45a.csv", index=False, encoding="utf-8")
print(f"[v45] sub_v45a.csv: v42 with {len(h)} seen rows from the v43 setting (span blend 0.5)")
EOF
echo "===== 2. seen cost-term grid (grouped split) ====="
python -u seen_align4.py --mode eval --priors ../feats/priors_val.pkl --bank ../feats/emb_ft_train.npz --ids ../data/val_grp_ids.txt --exclude_tracks $H --yaw_dir ../feats/yaw_aens --base ../feats/ret_grpS_ft_val.csv --workers 12 --out ../feats/salign4_val.csv < /dev/null | grep --line-buffered -vE "\[salign\] cfg"
GO=$(python -c "import json; b = json.load(open('../feats/salign4_val_best.json')); print(1 if b['score'] >= 0.8623 + 0.001 else 0)")
if [ "$GO" = "1" ]; then
  echo "===== 3. test -> sub_v45b ====="
  python -u seen_align4.py --mode test --priors ../feats/priors_full.pkl --bank ../feats/emb_ftall_train.npz --query ../feats/emb_ftall_validation.npz --yaw_dir ../feats/yaw_fused2 --base ../subs/sub_v39.csv --skip_ids ../subs/sub_heldout_align_v39.csv --config ../feats/salign4_val_best.json --out ../subs/sub_seen_align_v45.csv < /dev/null | grep --line-buffered -vE "cfg"
  python - << 'EOF'
import pandas as pd
s = pd.read_csv("../subs/sub_v42.csv", encoding="utf-8").set_index("clip_id")
h = pd.read_csv("../subs/sub_seen_align_v45.csv", encoding="utf-8").set_index("clip_id")
s.loc[h.index, h.columns] = h.values
s.reset_index().to_csv("../subs/sub_v45b.csv", index=False, encoding="utf-8")
print(f"[v45] sub_v45b.csv: v42 with {len(h)} seen rows from the v45 grid best")
EOF
else
  echo "[v45] cost-term grid: no gain >= 0.001 over the v43 setting (0.8623)"
fi
python - << 'EOF'
import json
b = json.load(open("../feats/salign4_val_best.json")); go = b["score"] >= 0.8623 + 0.001
pick = dict(rows="../subs/sub_seen_align_v45.csv" if go else "../subs/sub_seen_align_v43.csv", name="v45" if go else "v43",
            grouped=b["score"] if go else 0.8623)
json.dump(pick, open("../feats/seen_pick.json", "w"), indent=1); print(f"[v45] seen pick: {pick}")
EOF
echo "[v45] done"
EOP
