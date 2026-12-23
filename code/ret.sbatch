#!/bin/bash
#SBATCH --job-name=f1_ret
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
/scratch/ln2614/f1/ctr_gpu.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
python -u retrieve.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --bank ../feats/emb_train.npz --ids ../data/val_ids.txt --exclude_bank_tracks 2025_hungarian,2025_canadian,2025_austrian --out ../feats/ret_val.csv
THR=$(python -c "import json; print(json.load(open('../feats/ret_val_thr.json'))['unknown_thr'])")
echo "unknown threshold: $THR"
python -u retrieve.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --bank ../feats/emb_train.npz --query ../feats/emb_validation.npz --unknown_thr $THR --fallback_csv ../subs/sub_heldout.csv --out ../subs/sub_retrieval_v2.csv
EOP
