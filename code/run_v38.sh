#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v38
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v38 (CPU, after v37): combine the two unseen-branch wins.
#   v37: wider speed-scale range in the matcher (0.60-1.30) -> sim 0.8159 -> 0.8522 weighted; bank 0.8592 unweighted
#   v36: bank alignment from the v29 rows -> 0.8723 weighted
#  1. sim: matcher range 0.50-1.40 (is wider still better?) -> best range; its bank
#  2. sim: bank alignment starting from the best-range rows (w_app 0/5/10, delta 5) vs v36's 0.8723
#  3. test: alignment from the matching test rows -> sub_v38 (v33b seen rows + new unseen rows)
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
TT=2025_dutch,2025_miami,2025_são_paulo
THR=$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['share'])")
echo "===== 1. simulation: speed-scale range 0.50-1.40 ====="
N=fsLa50
if [ ! -f ../feats/${N}_cluster_scores.csv ]; then
  for T in 2025_hungarian 2025_canadian 2025_austrian; do
    python -u match.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --yaw_dir ../feats/yaw_mix3_h --gain 1.0 --sigma 3 --sigma_v 0.05 --cauchy_c 15 --alpha_sim 0.50,1.40,46 --workers 22 --ids ../feats/fs14_unknown.txt --restrict_tracks $T --out ../feats/${N}_$T.csv --calib_out ../feats/fsL_calib_tmp.json > /dev/null < /dev/null
  done
  python -u heldout.py --mode eval --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz" --ret_diag ../feats/ret_fs_val_diag.csv --share_thr $THR --tracks $H --preds ../feats/${N}_2025_hungarian.csv,../feats/${N}_2025_canadian.csv,../feats/${N}_2025_austrian.csv --priors ../feats/priors_val.pkl --out ../feats/${N}_cluster.csv < /dev/null > /dev/null
fi
python - << 'EOF'
import json, numpy as np, pandas as pd
w = pd.read_csv("../feats/w_ho.csv").set_index("clip_id").w; r = {}
for n in ["fsLa60", "fsLa50"]:
    sc = pd.read_csv(f"../feats/{n}_cluster_scores.csv").set_index("clip_id")
    r[n] = np.average(sc.score, weights=w.reindex(sc.index).fillna(0).to_numpy())
    print(f"  {n}: score {sc.score.mean():.4f}  weighted {r[n]:.4f}")
pick = "fsLa50" if r["fsLa50"] > r["fsLa60"] + 0.001 else "fsLa60"
json.dump({"run": pick, "range": {"fsLa60": "0.60,1.30,36", "fsLa50": "0.50,1.40,46"}[pick]}, open("../feats/v38_pick.json", "w"))
print("[v38] range:", pick)
EOF
N=$(python -c "import json; print(json.load(open('../feats/v38_pick.json'))['run'])")
AR=$(python -c "import json; print(json.load(open('../feats/v38_pick.json'))['range'])")
if [ "$N" = "fsLa50" ]; then
  P=../feats/${N}_2025_hungarian.csv,../feats/${N}_2025_canadian.csv,../feats/${N}_2025_austrian.csv
  python -u heldout_bank.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --emb "../feats/emb_cpu_train_s*of4.npz" --yaw_dir ../feats/yaw_mix3_h --gain 1.0 --cluster_csv ../feats/${N}_cluster.csv --tracks $H --preds $P --ratio 2 --inl_s 0.5 --out ../feats/fsM_bank.csv < /dev/null | grep -E "best:" || true
  SIMBASE=../feats/fsM_bank.csv; BANKCFG=../feats/fsM_bank_best.json
else
  SIMBASE=../feats/fsL_bank.csv; BANKCFG=../feats/fsL_bank_best.json
fi
echo "===== 2. simulation: bank alignment from $SIMBASE ====="
python -u bank_align.py --mode eval --priors ../feats/priors_val.pkl --emb "../feats/emb_cpu_train_s*of4.npz" --yaw_dir ../feats/yaw_mix3_h --base $SIMBASE --tracks $H --w_apps 0,5,10 --deltas 5 --workers 3 --out ../feats/fsN_align.csv < /dev/null | grep -E "^\s+run|^\s*input|_r4_|_r1_align|best" | head -20
python - << 'EOF'
import json
b = json.load(open("../feats/fsN_align_best.json"))
print(f"[v38] alignment from wider-range rows: weighted {b['score_w']:.4f} (input {b['input_w']:.4f}); v36 (from v29 rows): 0.8723")
EOF
echo "===== 3. test ====="
if [ "$N" = "fsLa50" ]; then
  for T in 2025_dutch 2025_miami 2025_são_paulo; do
    python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --yaw_dir ../feats/yaw_mix3 --gain 1.0 --sigma 3 --sigma_v 0.05 --cauchy_c 15 --alpha_sim $AR --workers 22 --ids ../feats/ho_v15_test_unknown.txt --restrict_tracks $T --out ../feats/ho_v38test_$T.csv < /dev/null | tail -1
  done
  TP=../feats/ho_v38test_2025_dutch.csv,../feats/ho_v38test_2025_miami.csv,../feats/ho_v38test_2025_são_paulo.csv
  python -u heldout.py --mode test --data_dir ../data --emb "../feats/emb_cpu_validation_s*of3.npz" --ret_diag ../subs/sub_retrieval_cpu_v3_diag.csv --share_thr $THR --tracks $TT --preds $TP --out ../subs/sub_heldout_cluster_v38.csv < /dev/null | grep -E "assignment|agrees" || true
  python -u heldout_bank.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/yaw_mix3 --gain 1.0 --cluster_csv ../subs/sub_heldout_cluster_v38.csv --tracks $TT --preds $TP --config $BANKCFG --out ../subs/sub_heldout_bank_v38.csv < /dev/null | grep -E "changed" || true
  TB=../subs/sub_heldout_bank_v38.csv
else
  TB=../subs/sub_heldout_bank_v37.csv
fi
python - << EOF
import pandas as pd
keep = pd.read_csv("../subs/sub_heldout_bank_v33b.csv", encoding="utf-8").clip_id
b = pd.read_csv("$TB", encoding="utf-8").set_index("clip_id").reindex(keep).reset_index()
b.to_csv("../subs/ho_base_v38.csv", index=False, encoding="utf-8"); print(f"[v38] test base: {len(b)} unseen-routed clips from $TB")
EOF
python -u bank_align.py --mode test --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/yaw_mix3 --base ../subs/ho_base_v38.csv --tracks $TT --config ../feats/fsN_align_best.json --out ../subs/sub_heldout_align_v38.csv < /dev/null
python - << 'EOF'
import pandas as pd
s = pd.read_csv("../subs/sub_v33b.csv", encoding="utf-8").set_index("clip_id")
h = pd.read_csv("../subs/sub_heldout_align_v38.csv", encoding="utf-8").set_index("clip_id")
s.loc[h.index, h.columns] = h.values
s.reset_index().to_csv("../subs/sub_v38.csv", index=False, encoding="utf-8")
v36 = pd.read_csv("../subs/sub_v36.csv", encoding="utf-8").set_index("clip_id").reindex(h.index)
print(f"[v38] sub_v38.csv written; vs v36 on unseen clips: track changed {(v36.track != h.track).sum()}, "
      f"start moved > 0.005 lap {(abs(v36.fraction_start - h.fraction_start) > 0.005).sum()} of {len(h)}")
EOF
echo "[v38] done"
EOP
