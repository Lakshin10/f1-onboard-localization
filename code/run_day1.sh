#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_day1
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Day 1 (CPU): grouped ("other session") validation + proxy check + cheap learned head.
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
echo "===== 1. session-like grouped validation split ====="
python -u session_split.py --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz"
echo "===== 2. frozen retrieval on the grouped split (does it look like test?) ====="
python -u retrieve.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --bank "../feats/emb_cpu_train_s*of4.npz" --ids ../data/val_grp_ids.txt --exclude_bank_tracks $H --end_mode joint --out ../feats/ret_grp_val.csv | grep -E "end_mode=joint|SCORE  plain|track accuracy" | head -4
python - << 'EOF'
import json, numpy as np, pandas as pd
from shift_check import shift
thr = json.load(open("../feats/ret_joint_val_thr.json"))["share"]
td = pd.read_csv("../subs/sub_v10s_diag.csv").set_index("clip_id"); td = td[td.share >= thr]
cols = ["conf", "share", "peak", "alpha", "n_frames"]
for name, f, sf in (("random split (old)", "../feats/ret_joint_val_diag.csv", "../feats/ret_joint_val_scores.csv"),
                    ("grouped split (new)", "../feats/ret_grp_val_diag.csv", "../feats/ret_grp_val_scores.csv")):
    vd = pd.read_csv(f).set_index("clip_id"); sc = pd.read_csv(sf).set_index("clip_id")
    vd = vd[vd.share >= thr].join(sc[["score", "track_ok"]], how="inner"); vd = vd[vd.track_ok]
    shift(vd, td, cols, f"{name}: seen validation vs test")
    print(f"[proxy] {name}: seen score {vd.score.mean():.4f}")
EOF
echo "===== 3. cheap learned head on cached descriptors ====="
python -u head_train.py --data_dir ../data --priors ../feats/priors_val.pkl --val_ids ../data/val_grp_ids.txt --steps 6000 --threads 24
if [ -f ../feats/emb_head_train.npz ]; then
  python -u retrieve.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --bank ../feats/emb_head_train.npz --ids ../data/val_grp_ids.txt --exclude_bank_tracks $H --end_mode joint --out ../feats/ret_grp_head_val.csv | grep -E "end_mode=joint|SCORE  plain|track accuracy" | head -4
  echo "(frozen on the same grouped split: see section 2)"
fi
echo "[day1] done"
EOP
