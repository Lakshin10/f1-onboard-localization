#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_rettag
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Retrieval eval + test for embedding set TAG (held-out rows from the v4 clustering).
/scratch/ln2614/f1/ctr.sh << EOP
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:\$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
echo "TAG=$TAG"
python -u retrieve.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --bank "../feats/emb_${TAG}_train_s*of4.npz" --ids ../data/val_ids.txt --exclude_bank_tracks 2025_hungarian,2025_canadian,2025_austrian --out ../feats/ret_${TAG}_val.csv
THR=\$(python -c "import json; print(json.load(open('../feats/ret_${TAG}_val_thr.json'))['share'])")
ENDM=\$(python -c "import json; print(json.load(open('../feats/ret_${TAG}_val_thr.json'))['end_mode'])")
python -u retrieve.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --bank "../feats/emb_${TAG}_train_s*of4.npz" --query "../feats/emb_${TAG}_validation_s*of3.npz" --unknown_rule share --unknown_thr \$THR --end_mode \$ENDM --fallback_csv ../subs/sub_heldout_cluster.csv --out ../subs/sub_ret_${TAG}.csv | tail -4
EOP
