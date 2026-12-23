#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_ho7
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Held-out circuits via appearance clustering + geometric naming, then submission v7 (yaw from the +-12 step model).
# Needs: ret_cpu3 eval/test outputs, feats/yaw_learned + feats/calib_learned.json (f1_learn).
YAWDIR=${YAWDIR:-../feats/yaw_learned12}
CALIB=${CALIB:-../feats/calib_learned.json}
/scratch/ln2614/f1/ctr.sh << EOP
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:\$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
THR=\$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['share'])")
ENDM=\$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['end_mode'])")
GAIN=\$(python -c "import json; print(json.load(open('$CALIB'))['gain'])")
echo "share thr \$THR  end_mode \$ENDM  yaw $YAWDIR  gain \$GAIN"

echo "===== EVAL: simulated held-out circuits (hungarian, canadian, austrian) ====="
python -u heldout.py --mode eval --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz" --ret_diag ../feats/ret_cpu3_val_diag.csv --share_thr \$THR --unknown_ids_out ../feats/ho7_val_unknown.txt
for T in 2025_hungarian 2025_canadian 2025_austrian; do
  python -u match.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --yaw_dir $YAWDIR --ids ../feats/ho7_val_unknown.txt --gain \$GAIN --restrict_tracks \$T --out ../feats/ho7val_\$T.csv --calib_out ../feats/calib_tmp7.json --workers 22 | grep -E "track accuracy|SCORE  plain" | head -2
done
python -u heldout.py --mode eval --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz" --ret_diag ../feats/ret_cpu3_val_diag.csv --share_thr \$THR --tracks 2025_hungarian,2025_canadian,2025_austrian --preds ../feats/ho7val_2025_hungarian.csv,../feats/ho7val_2025_canadian.csv,../feats/ho7val_2025_austrian.csv --priors ../feats/priors_val.pkl --out ../feats/ho7val_cluster.csv

echo "===== TEST: Netherlands, Miami, Sao Paulo ====="
python -u heldout.py --mode test --data_dir ../data --emb "../feats/emb_cpu_validation_s*of3.npz" --ret_diag ../subs/sub_retrieval_cpu_v3_diag.csv --share_thr \$THR --unknown_ids_out ../feats/ho7_test_unknown.txt
for T in 2025_dutch 2025_miami 2025_são_paulo; do
  python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --yaw_dir $YAWDIR --ids ../feats/ho7_test_unknown.txt --gain \$GAIN --restrict_tracks \$T --out ../feats/ho7test_\$T.csv --workers 22 | tail -1
done
python -u heldout.py --mode test --data_dir ../data --emb "../feats/emb_cpu_validation_s*of3.npz" --ret_diag ../subs/sub_retrieval_cpu_v3_diag.csv --share_thr \$THR --tracks 2025_dutch,2025_miami,2025_são_paulo --preds ../feats/ho7test_2025_dutch.csv,../feats/ho7test_2025_miami.csv,../feats/ho7test_2025_são_paulo.csv --out ../subs/sub_heldout_cluster_v7.csv
python -u retrieve.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --bank "../feats/emb_cpu_train_s*of4.npz" --query "../feats/emb_cpu_validation_s*of3.npz" --unknown_rule share --unknown_thr \$THR --end_mode \$ENDM --fallback_csv ../subs/sub_heldout_cluster_v7.csv --out ../subs/sub_v7_ho12.csv
EOP
