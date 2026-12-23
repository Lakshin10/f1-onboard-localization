#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v63
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v63 (CPU, deadline night): member F = widest distance-scale range (kappa 0.80-1.20 / 0.01, start 2.5 m), TEST ONLY
#  (no time for eval; same alignment config as E) -> final_v63_f (F), _ef (E+F), _def (D+E+F), _hedge_ef (E+F on v56b)
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
set -e
echo "===== test member F ($(date +%H:%M)) ====="
python -u seen_align5.py --mode test --grid 2.5 --bin 10 --kappas 0.80,1.20,0.01 --priors ../feats/priors_full.pkl \
  --bank ../feats/emb_ftall_train.npz --query ../feats/emb_ftall_validation.npz --yaw_dir ../feats/yaw_fused2 \
  --base ../subs/sub_v39.csv --skip_ids ../subs/sub_heldout_align_v39.csv --config ../feats/s61E_val_best.json \
  --workers 22 --out ../subs/sub_seen_v61F.csv < /dev/null | grep --line-buffered -E "usable|test"
python -u v63_files.py f=F ef=E+F def=D+E+F hedge_ef=E+F@56b
echo "[v63] done ($(date +%H:%M))"
EOP
