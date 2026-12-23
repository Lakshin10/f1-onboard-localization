#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v54a
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v54a (CPU): N-way fusion of the unseen row sets: cur (v51a, old yaw) / stn (self-trained yaw) / stc (old+new yaw),
#  mean or medoid where the sets agree within 50 m. Reference = stn+cur:mean (= v53, 0.8857). Gate +0.0015 weighted,
#  no circuit more than 0.005 below v53 -> (stc test chain if needed) -> subs/final_v43_v54a.csv
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
source chain_test.sh
H=2025_hungarian,2025_canadian,2025_austrian
python -u fuse_pick.py --mode eval --priors ../feats/priors_val.pkl --sets cur=../feats/fsV_v0.5_h3.csv:../subs/sub_heldout_v51a.csv,stn=../feats/fsZstn_h2_v0.5.csv:../subs/sub_heldout_v53new.csv,stc=../feats/fsZstc_h2_v0.5.csv:../subs/sub_heldout_v54stc.csv --combos stn+cur,stn+cur+stc,stn+stc+cur,cur+stn+stc,stc+cur --ref_rows stn+cur:mean --gain 0.0015 --pick ../feats/v54a_pick.json < /dev/null
GO=$(python -c "import json; print(1 if json.load(open('../feats/v54a_pick.json'))['go'] else 0)")
if [ "$GO" != "1" ]; then echo "[v54a] no fusion beat v53 -> final_v43_v54a not written"; echo "[v54a] done"; exit 0; fi
NEED=$(python -c "import json; print(1 if 'stc' in json.load(open('../feats/v54a_pick.json'))['names'] else 0)")
if [ "$NEED" = "1" ] && [ ! -f ../subs/sub_heldout_v54stc.csv ]; then
  echo "===== stc test chain ====="
  chain_test yaw_stcm ../feats/fsYstc_bank_best.json ../feats/fsZstc_h2_v0.5_best.json ../subs/sub_heldout_v54stc.csv v54stc
fi
python -u fuse_pick.py --mode test --priors ../feats/priors_full.pkl --pick ../feats/v54a_pick.json --out ../subs/sub_heldout_v54a.csv < /dev/null
final_from ../subs/sub_heldout_v54a.csv ../subs/final_v43_v54a.csv
echo "[v54a] done"
EOP
