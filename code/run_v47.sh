#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v47
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v47 (CPU, after v44): UNSEEN global synchronisation (sync_align.py) of all test clips of a circuit from pairwise frame
#  matches, on top of the v44 pick rows. Grid: lsq / spec / spec_lsq x anchor 0.03/0.1/0.3/1 x sync/avg.
#  Gate: +0.002 weighted over the input rows and all circuits improve -> test -> sub_heldout_v47.csv.
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
H=2025_hungarian,2025_canadian,2025_austrian
TT=2025_dutch,2025_miami,2025_são_paulo
PK=../feats/v44_pick.json
J(){ python -c "import json; print(json.load(open(\"$1\"))[\"$2\"])"; }
ES=$(J $PK emb_sim); ET=$(J $PK emb_test); CF=$(J $PK cfg); SR=$(J $PK sim_rows); TR=$(J $PK test_rows); REF=$(J $PK score_w)
echo "[pick] v44: emb_sim $ES  cfg $CF  sim rows $SR  test rows $TR  sim score $REF"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
echo "===== simulation ====="
python -u sync_align.py --mode eval --priors ../feats/priors_val.pkl --emb "$ES" --yaw_dir ../feats/yaw_mix3_h --rows $SR --tracks $H --lams 0.03,0.1,0.3,1 --out ../feats/fsU_sync.csv < /dev/null
GO=$(python -c "import json; b = json.load(open('../feats/fsU_sync_best.json')); print(1 if b['score_w'] >= b['input_w'] + 0.002 and b['per_ok'] else 0)")
if [ "$GO" != "1" ]; then echo "[v47] no gain -> not used"; echo "[v47] done"; exit 0; fi
echo "===== test ====="
python -u sync_align.py --mode test --priors ../feats/priors_full.pkl --emb "$ET" --yaw_dir ../feats/yaw_mix3 --rows $TR --tracks $TT --config ../feats/fsU_sync_best.json --out ../subs/sub_heldout_v47.csv < /dev/null
echo "[v47] done"
EOP
