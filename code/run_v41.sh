#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v41
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v41 (CPU): UNSEEN circuits - speed profile rebuilt from the aligned clips (self-calibration), then re-aligned.
#  sim: calib_v.py on the v39 simulation rows (lam 1.0 / 0.5) -> bank_align with the v39 setting (w_app 20, delta 5,
#  6 rounds) vs v39's 0.8756; test only if >= +0.002 -> sub_v41 (sub_v39 with new unseen rows)
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
TT=2025_dutch,2025_miami,2025_são_paulo
echo "===== 1. simulation ====="
for LAM in 1.0 0.5; do
  python -u calib_v.py --priors ../feats/priors_val.pkl --rows ../feats/fsP_align.csv --yaw_dir ../feats/yaw_mix3_h --tracks $H --lam $LAM --out ../feats/priors_val_cal$LAM.pkl < /dev/null
  python -u bank_align.py --mode eval --priors ../feats/priors_val_cal$LAM.pkl --emb "../feats/emb_cpu_train_s*of4.npz" --yaw_dir ../feats/yaw_mix3_h --base ../feats/fsM_bank.csv --tracks $H --w_apps 20 --deltas 5 --admit 0.3,0.5,0.7,0.9,1.0,1.0 --workers 2 --out ../feats/fsQ${LAM}_align.csv < /dev/null | grep -E "^\s+run|^\s*input|w20_d5_r5_align|w20_d5_r6_align|best"
done
python - << 'EOF'
import json
r = {l: json.load(open(f"../feats/fsQ{l}_align_best.json")) for l in ["1.0", "0.5"]}
b = max(r, key=lambda l: r[l]["score_w"])
print(f"[v41] lam 1.0: {r['1.0']['score_w']:.4f}  lam 0.5: {r['0.5']['score_w']:.4f}  (v39: 0.8756)")
json.dump({"lam": b, "go": r[b]["score_w"] >= 0.8756 + 0.002}, open("../feats/v41_pick.json", "w"))
EOF
GO=$(python -c "import json; print(1 if json.load(open('../feats/v41_pick.json'))['go'] else 0)")
LAM=$(python -c "import json; print(json.load(open('../feats/v41_pick.json'))['lam'])")
if [ "$GO" != "1" ]; then echo "[v41] no gain over v39 -> keep v39"; echo "[v41] done"; exit 0; fi
echo "===== 2. test (lam $LAM) -> sub_v41 ====="
python -u calib_v.py --priors ../feats/priors_full.pkl --rows ../subs/sub_heldout_align_v39.csv --yaw_dir ../feats/yaw_mix3 --tracks $TT --lam $LAM --out ../feats/priors_full_cal.pkl < /dev/null
python -u bank_align.py --mode test --priors ../feats/priors_full_cal.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/yaw_mix3 --base ../subs/ho_base_v38.csv --tracks $TT --config ../feats/fsQ${LAM}_align_best.json --out ../subs/sub_heldout_align_v41.csv < /dev/null
python - << 'EOF'
import pandas as pd
s = pd.read_csv("../subs/sub_v39.csv", encoding="utf-8").set_index("clip_id")
h = pd.read_csv("../subs/sub_heldout_align_v41.csv", encoding="utf-8").set_index("clip_id")
v39 = s.reindex(h.index).copy()
s.loc[h.index, h.columns] = h.values
s.reset_index().to_csv("../subs/sub_v41.csv", index=False, encoding="utf-8")
print(f"[v41] sub_v41.csv written; vs v39: start moved > 0.005 lap {(abs(v39.fraction_start - h.fraction_start) > 0.005).sum()} of {len(h)}")
EOF
echo "[v41] done"
EOP
