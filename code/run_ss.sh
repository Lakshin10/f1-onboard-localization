#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_ss
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v13: span + path from the sequence model's learned speed (speed_span.py)
#   eval seen   : joint retrieval rows of the validation clips (yaw_seq = eval-model files)
#   eval held-out: full-circuit simulation rows fs11 (yaw_seq_h)
#   test        : sub_v11 -> sub_v13 (rules-safe);  bank flip-only v12f -> sub_v13b (transductive)
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
echo "===== eval: seen circuits ====="
python -u speed_span.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --pred ../feats/ret_joint_val.csv --yaw_dir ../feats/yaw_seq --out ../feats/ss_seen.csv --label "seen circuits (joint rows)"
echo "===== eval: held-out circuits (full-circuit simulation) ====="
python -u speed_span.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --pred ../feats/fs11_cluster.csv --yaw_dir ../feats/yaw_seq_h --out ../feats/ss_ho.csv --label "held-out (fs11 rows)"
echo "===== test: v13 = v11 + speed span/path ====="
python -u speed_span.py --mode test --priors ../feats/priors_full.pkl --pred ../subs/sub_v11.csv --yaw_dir ../feats/yaw_seq --seen_cfg ../feats/ss_seen_best.json --heldout_cfg ../feats/ss_ho_best.json --heldout_csv ../subs/sub_heldout_cluster_v11.csv --out ../subs/sub_v13.csv
echo "===== bank flip-only (safer variant of v12) -> v12f, + speed span/path -> v13b ====="
python - << 'EOF'
import json
c = json.load(open("../feats/fs11_bank_r2_i0.5_best.json"))
c["variant"], c["round"] = "flip", 3
json.dump(c, open("../feats/bank_flip.json", "w"))
print("[v12f] config", c)
EOF
TT=2025_dutch,2025_miami,2025_são_paulo
TP=../feats/ho_v11test_2025_dutch.csv,../feats/ho_v11test_2025_miami.csv,../feats/ho_v11test_2025_são_paulo.csv
python -u heldout_bank.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/yaw_seq --gain 1.0 --cluster_csv ../subs/sub_heldout_cluster_v11.csv --tracks $TT --preds $TP --config ../feats/bank_flip.json --out ../subs/sub_heldout_bank_v12f.csv | grep -vE "^\[ret\]"
THR=$(python -c "import json; print(json.load(open('../feats/ret_joint_val_thr.json'))['share'])")
python -u retrieve.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --bank "../feats/emb_cpu_train_s*of4.npz" --query "../feats/emb_cpu_validation_s*of3.npz" --unknown_rule share --unknown_thr $THR --end_mode joint --fallback_csv ../subs/sub_heldout_bank_v12f.csv --out ../subs/sub_v12f.csv | tail -2
python -u speed_span.py --mode test --priors ../feats/priors_full.pkl --pred ../subs/sub_v12f.csv --yaw_dir ../feats/yaw_seq --seen_cfg ../feats/ss_seen_best.json --heldout_cfg ../feats/ss_ho_best.json --heldout_csv ../subs/sub_heldout_bank_v12f.csv --out ../subs/sub_v13b.csv
echo "[v13] done"
EOP
