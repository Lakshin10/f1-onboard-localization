#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v55
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v55 (CPU): shared-end groups (clips = windows ending on the same frame of one source video).
#  1. seen grouped-split rows of the current seen setting (v43: w320 d100 p1 x2 hyb, span blend 0.5)
#  2. links3.py: exact last-frame groups; rule A (exact labels from a longer train window / exact end from a shorter
#     one) and rule C (consensus end in test-only groups), each validated (seen grouped split; unseen simulation)
#     and applied to test only if it helps -> subs/final_v55.csv (= final_v43_v53 with the linked rows changed)
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
H=2025_hungarian,2025_canadian,2025_austrian
echo "===== 1. seen grouped-split rows (v43 setting) ====="
python -u seen_align3.py --mode eval --priors ../feats/priors_val.pkl --bank ../feats/emb_ft_train.npz --ids ../data/val_grp_ids.txt --exclude_tracks $H --yaw_dir ../feats/yaw_aens --base ../feats/ret_grpS_ft_val.csv --w_apps 320 --deltas 100 --p2s 1.0 --extras 2 --blend_ws 0.5 --workers 2 --out ../feats/salign3_val_rows.csv < /dev/null | grep --line-buffered -E "best|input \(svoteP"
echo "===== 2. shared-end groups ====="
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12
python -u links3.py --data_dir ../data --val_rows ../feats/salign3_val_rows.csv --sim_rows ../feats/fsV53_sim.csv --sub ../subs/final_v43_v53.csv --out_sub ../subs/final_v55.csv --workers 20 < /dev/null
echo "[v55] done"
EOP
