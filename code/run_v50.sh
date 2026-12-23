#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v50
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v50 (CPU, after v44): UNSEEN cost terms at the v44 pick setting: speed weight 0.5/1/2 x heading sigma 2/3/4.5
#  (kappa sigma 0.035, Cauchy 15). Gate: +0.002 over the v44 pick and all circuits >= the pick -> test ->
#  sub_heldout_v50.csv. Writes feats/v50_best.json.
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
echo "===== simulation: cost-term grid at $ARGS ====="
for WV in 0.5 1 2; do for SH in 2 3 4.5; do
  python -u bank_align.py --mode eval --priors ../feats/priors_val.pkl --emb "$ES" --yaw_dir ../feats/yaw_mix3_h --base ../feats/fsM_bank.csv --tracks $H $ARGS --w_v $WV --sig_h $SH --workers 1 --out ../feats/fsV_v${WV}_h${SH}.csv < /dev/null > /dev/null 2>&1 &
done; done
wait
python - << EOF
import json, glob
R = {f: json.load(open(f)) for f in sorted(glob.glob("../feats/fsV_v*_h*_best.json"))}
for f, r in R.items():
    print(f"[v50] w_v {r['w_v']:<4g} sig_h {r['sig_h']:<4g}: weighted {r['score_w']:.4f}  per {r['per']}")
f = max(R, key=lambda k: R[k]["score_w"]); b = R[f]
base = [r for r in R.values() if r["w_v"] == 1 and r["sig_h"] == 3]
per_ok = all(b["per"][k] >= base[0]["per"][k] for k in b["per"]) if base else True
go = b["score_w"] >= $REF + 0.002 and per_ok
print(f"[v50] best w_v {b['w_v']:g} sig_h {b['sig_h']:g}: {b['score_w']:.4f} vs v44 pick $REF -> go {go}")
json.dump(dict(go=go, score_w=b["score_w"], cfg=f), open("../feats/v50_best.json", "w"))
EOF
GO=$(J ../feats/v50_best.json go)
if [ "$GO" != "True" ]; then echo "[v50] no gain -> not used"; echo "[v50] done"; exit 0; fi
CF2=$(J ../feats/v50_best.json cfg)
echo "===== test ====="
python -u bank_align.py --mode test --priors ../feats/priors_full.pkl --emb "$ET" --yaw_dir ../feats/yaw_mix3 --base ../subs/ho_base_v38.csv --tracks $TT --config $CF2 --out ../subs/sub_heldout_v50.csv < /dev/null | grep --line-buffered -vE "^\[align\] cfg"
echo "[v50] done"
EOP
