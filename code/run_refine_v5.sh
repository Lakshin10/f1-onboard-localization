#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_ref5
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Held-out refinement: naming check + joint positioning + circuit speed profile -> submission v5.
# Uses outputs of run_heldout_v4.sh (hoval_*.csv, hotest_*.csv) and f1_learn (yaw_learned, calib_learned.json).
# Optional: FORCE="3:2025_dutch" sbatch run_refine_v5.sh   (rename test clusters after checking the naming table)
FORCE=${FORCE:-}
/scratch/ln2614/f1/ctr.sh << EOP
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:\$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
THR=\$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['share'])")
ENDM=\$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['end_mode'])")
GAIN=\$(python -c "import json; print(json.load(open('../feats/calib_learned.json'))['gain'])")
echo "share thr \$THR  end_mode \$ENDM  gain \$GAIN  force '$FORCE'"

echo "===== EVAL: simulated held-out circuits ====="
python -u heldout.py --mode eval --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz" --ret_diag ../feats/ret_cpu3_val_diag.csv --share_thr \$THR --tracks 2025_hungarian,2025_canadian,2025_austrian --preds ../feats/hoval_2025_hungarian.csv,../feats/hoval_2025_canadian.csv,../feats/hoval_2025_austrian.csv --priors ../feats/priors_val.pkl --out ../feats/hoval_cluster.csv | grep -E "SCORE  plain|track accuracy"
python -u refine_heldout.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --emb "../feats/emb_cpu_train_s*of4.npz" --yaw_dir ../feats/yaw_learned --gain \$GAIN --start_csv ../feats/hoval_cluster.csv --clusters_csv ../feats/hoval_cluster_clusters.csv --out ../feats/hoval_refined.csv
SPM=\$(python -c "import json; print(json.load(open('../feats/hoval_refined_meta.json'))['speed_mode'])")
echo "speed mode chosen on eval: \$SPM"

echo "===== TEST: Netherlands, Miami, Sao Paulo ====="
python -u heldout.py --mode test --data_dir ../data --emb "../feats/emb_cpu_validation_s*of3.npz" --ret_diag ../subs/sub_retrieval_cpu_v3_diag.csv --share_thr \$THR --tracks 2025_dutch,2025_miami,2025_são_paulo --preds ../feats/hotest_2025_dutch.csv,../feats/hotest_2025_miami.csv,../feats/hotest_2025_são_paulo.csv --out ../subs/sub_heldout_cluster.csv | grep -E "cluster sizes|assignment"
python -u refine_heldout.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/yaw_learned --gain \$GAIN --start_csv ../subs/sub_heldout_cluster.csv --clusters_csv ../subs/sub_heldout_cluster_clusters.csv --force_assign "$FORCE" --speed_mode \$SPM --out ../subs/sub_heldout_refined.csv
python -u retrieve.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --bank "../feats/emb_cpu_train_s*of4.npz" --query "../feats/emb_cpu_validation_s*of3.npz" --unknown_rule share --unknown_thr \$THR --end_mode \$ENDM --fallback_csv ../subs/sub_heldout_refined.csv --out ../subs/sub_retrieval_cpu_v5.csv | tail -3
EOP
