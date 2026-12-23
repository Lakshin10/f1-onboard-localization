#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_retcpu3
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
python -u retrieve.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --bank "../feats/emb_cpu_train_s*of4.npz" --ids ../data/val_ids.txt --exclude_bank_tracks 2025_hungarian,2025_canadian,2025_austrian --out ../feats/ret_cpu3_val.csv
THR=$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['share'])")
ENDM=$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['end_mode'])")
FB=../subs/sub_heldout_learned.csv; [ -f $FB ] || FB=../subs/sub_heldout.csv
echo "share threshold $THR   end_mode $ENDM   fallback $FB"
python -u retrieve.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --bank "../feats/emb_cpu_train_s*of4.npz" --query "../feats/emb_cpu_validation_s*of3.npz" --unknown_rule share --unknown_thr $THR --end_mode $ENDM --fallback_csv $FB --out ../subs/sub_retrieval_cpu_v3.csv
EOP
