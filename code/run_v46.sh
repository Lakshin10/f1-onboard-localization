#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v46
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v46 (CPU, after v44): UNSEEN speed-profile self-calibration (v41 idea) on top of the v44 pick: speed profile rebuilt
#  from the picked simulation rows (lam 1.0 / 0.5), then the picked alignment setting re-run with it. Gate: +0.002 over
#  the v44 pick -> test -> sub_heldout_v46.csv. Writes feats/v46_best.json.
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
ARGS=$(python cfg_args.py $CF)
for LAM in 1.0 0.5; do
  echo "===== simulation lam $LAM ====="
  python -u calib_v.py --priors ../feats/priors_val.pkl --rows $SR --yaw_dir ../feats/yaw_mix3_h --tracks $H --lam $LAM --out ../feats/priors_val_cal46_$LAM.pkl < /dev/null
  python -u bank_align.py --mode eval --priors ../feats/priors_val_cal46_$LAM.pkl --emb "$ES" --yaw_dir ../feats/yaw_mix3_h --base ../feats/fsM_bank.csv --tracks $H $ARGS --workers 1 --out ../feats/fsT${LAM}_align.csv < /dev/null | grep --line-buffered -E "^\[align\] best"
done
python - << EOF
import json
r = {l: json.load(open(f"../feats/fsT{l}_align_best.json")) for l in ["1.0", "0.5"]}
b = max(r, key=lambda l: r[l]["score_w"]); go = r[b]["score_w"] >= $REF + 0.002
print(f"[v46] lam 1.0: {r['1.0']['score_w']:.4f}  lam 0.5: {r['0.5']['score_w']:.4f}  (v44 pick: $REF) -> go {go}")
json.dump(dict(lam=b, go=go, score_w=r[b]["score_w"], cfg=f"../feats/fsT{b}_align_best.json"), open("../feats/v46_best.json", "w"))
EOF
GO=$(J ../feats/v46_best.json go)
if [ "$GO" != "True" ]; then echo "[v46] no gain -> not used"; echo "[v46] done"; exit 0; fi
LAM=$(J ../feats/v46_best.json lam); CF2=$(J ../feats/v46_best.json cfg)
echo "===== test (lam $LAM) ====="
python -u calib_v.py --priors ../feats/priors_full.pkl --rows $TR --yaw_dir ../feats/yaw_mix3 --tracks $TT --lam $LAM --out ../feats/priors_full_cal46.pkl < /dev/null
python -u bank_align.py --mode test --priors ../feats/priors_full_cal46.pkl --emb "$ET" --yaw_dir ../feats/yaw_mix3 --base ../subs/ho_base_v38.csv --tracks $TT --config $CF2 --out ../subs/sub_heldout_v46.csv < /dev/null | grep --line-buffered -vE "^\[align\] cfg"
echo "[v46] done"
EOP
