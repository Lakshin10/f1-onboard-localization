#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_joint
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Seen circuits: whole-clip alignment (start + speed scale fitted together from all frames'
# neighbours, retrieve.py end_mode=joint) vs the per-frame vote. Held-out rows from v7.
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
python -u retrieve.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --bank "../feats/emb_cpu_train_s*of4.npz" --ids ../data/val_ids.txt --exclude_bank_tracks 2025_hungarian,2025_canadian,2025_austrian --end_mode joint --out ../feats/ret_joint_val.csv
THR=$(python -c "import json; print(json.load(open('../feats/ret_joint_val_thr.json'))['share'])")
ENDM=$(python -c "import json; print(json.load(open('../feats/ret_joint_val_thr.json'))['end_mode'])")
echo "[joint] share thr $THR  chosen end_mode $ENDM"
python -u diag_tail.py --label "seen circuits, joint" --scores ../feats/ret_joint_val_scores.csv | head -14
python -u retrieve.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --bank "../feats/emb_cpu_train_s*of4.npz" --query "../feats/emb_cpu_validation_s*of3.npz" --unknown_rule share --unknown_thr $THR --end_mode $ENDM --fallback_csv ../subs/sub_heldout_cluster_v7.csv --out ../subs/sub_v10s.csv | tail -4
echo "[joint] done"
EOP
