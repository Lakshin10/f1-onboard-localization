#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_bank
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v12: pseudo-labelled reference bank on held-out circuits (heldout_bank.py).
# 1) eval on the full-circuit simulation (fs11 = all clips of hungarian/canadian/austrian,
#    sequence-model yaw) over a small grid; best setting -> ../feats/bank_best.json
# 2) test: apply it to the v11 held-out rows -> subs/sub_heldout_bank_v12.csv
# 3) seen circuits (joint) + these rows -> subs/sub_v12.csv
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
FSP=../feats/fs11_2025_hungarian.csv,../feats/fs11_2025_canadian.csv,../feats/fs11_2025_austrian.csv
echo "===== STAGE 1: eval on the full-circuit simulation (fs11) ====="
for C in "2 0.5" "1.5 0.5" "2 0.3" "3 0.5"; do
  set -- $C
  echo "[grid] ratio $1  inl_s $2"
  python -u heldout_bank.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --emb "../feats/emb_cpu_train_s*of4.npz" --yaw_dir ../feats/yaw_seq_h --gain 1.0 --cluster_csv ../feats/fs11_cluster.csv --tracks $H --preds $FSP --ratio $1 --inl_s $2 --out ../feats/fs11_bank_r$1_i$2.csv | grep -vE "^\[ret\]|round [0-9]:"
done
python - << 'EOF'
import glob, json, shutil
c = [(json.load(open(f)), f) for f in glob.glob("../feats/fs11_bank_r*_best.json")]
for j, f in sorted(c, key=lambda x: -x[0]["score"]):
    print(f"{f}: {j['variant']} round {j['round']}  score {j['score']:.4f} (input {j['input_score']:.4f})")
best = max(c, key=lambda x: x[0]["score"])
shutil.copy(best[1], "../feats/bank_best.json")
print(f"[v12] chosen: {best[1]}  gain on simulated held-out clips {best[0]['score'] - best[0]['input_score']:+.4f}")
EOF
echo "===== STAGE 2: test held-out circuits ====="
TT=2025_dutch,2025_miami,2025_são_paulo
TP=../feats/ho_v11test_2025_dutch.csv,../feats/ho_v11test_2025_miami.csv,../feats/ho_v11test_2025_são_paulo.csv
python -u heldout_bank.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/yaw_seq --gain 1.0 --cluster_csv ../subs/sub_heldout_cluster_v11.csv --tracks $TT --preds $TP --config ../feats/bank_best.json --out ../subs/sub_heldout_bank_v12.csv | grep -vE "^\[ret\]"
echo "===== STAGE 3: seen (joint) + bank rows -> subs/sub_v12.csv ====="
THR=$(python -c "import json; print(json.load(open('../feats/ret_joint_val_thr.json'))['share'])")
python -u retrieve.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --bank "../feats/emb_cpu_train_s*of4.npz" --query "../feats/emb_cpu_validation_s*of3.npz" --unknown_rule share --unknown_thr $THR --end_mode joint --fallback_csv ../subs/sub_heldout_bank_v12.csv --out ../subs/sub_v12.csv | tail -3
echo "[v12] done"
EOP
