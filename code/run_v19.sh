#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v19
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v19, starting from the public best sub_v16b_w0.75 (0.8457):
#  A. seen circuits: reference bank among the TEST clips (new sessions match each other better
#     than the training bank), flip only                                    -> sub_v19s.csv
#  B. held-out: Cauchy (outlier-robust) heading loss, grid on the full-circuit simulation,
#     scored plain and weighted to look like test (w_ho.csv)
#  C. held-out redo with the best loss (if it beats squared error)         -> sub_v19.csv
#     + seen bank                                                           -> sub_v19b.csv
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
TT=2025_dutch,2025_miami,2025_são_paulo
THR=$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['share'])")
JTHR=$(python -c "import json; print(json.load(open('../feats/ret_joint_val_thr.json'))['share'])")
BASE=../subs/sub_v16b_w0.75.csv
HOB=../subs/sub_heldout_bank_v16b.csv

echo "===== A. seen-circuit reference bank on the test clips ====="
python - << 'EOF'
import json, pandas as pd, unicodedata
nfc = lambda x: unicodedata.normalize("NFC", x)
s = pd.read_csv("../subs/sub_v16b_w0.75.csv", encoding="utf-8")
ho = set(pd.read_csv("../subs/sub_heldout_bank_v16b.csv").clip_id)
seen = s[~s.clip_id.isin(ho)].copy()
seen.to_csv("../feats/seen_rows_v19.csv", index=False, encoding="utf-8")
tr = sorted(seen.track.map(nfc).unique())
open("../feats/seen_tracks_v19.txt", "w").write(",".join(tr))
open("../feats/seen_preds_v19.txt", "w").write(",".join(["../subs/sub_v10s.csv"] * len(tr)))
c = json.load(open("../feats/fs14_bank_best.json")); c["variant"], c["round"] = "flip", 2
json.dump(c, open("../feats/seen_bank_cfg.json", "w"))
print(f"[v19] {len(seen)} seen test rows on {len(tr)} circuits; bank config {c}")
EOF
python -u heldout_bank.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/yaw_ens --gain 1.0 --cluster_csv ../feats/seen_rows_v19.csv --tracks $(cat ../feats/seen_tracks_v19.txt) --preds $(cat ../feats/seen_preds_v19.txt) --config ../feats/seen_bank_cfg.json --out ../feats/seen_bank_v19.csv | grep -E "flips|changed"
python - << 'EOF'
import pandas as pd
s = pd.read_csv("../subs/sub_v16b_w0.75.csv", encoding="utf-8").set_index("clip_id")
b = pd.read_csv("../feats/seen_bank_v19.csv", encoding="utf-8").set_index("clip_id")
moved = (b.fraction_start - s.fraction_start.reindex(b.index)).abs() > 1e-6
s.loc[moved[moved].index, b.columns] = b.loc[moved[moved].index].values
s.reset_index().to_csv("../subs/sub_v19s.csv", index=False, encoding="utf-8")
print(f"[v19s] {int(moved.sum())} seen clips moved -> ../subs/sub_v19s.csv")
EOF

echo "===== B. robust heading loss on the full-circuit simulation ====="
for C in 0 4 8 15; do
  for T in 2025_hungarian 2025_canadian 2025_austrian; do
    python -u match.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --yaw_dir ../feats/yaw_ens_h --gain 1.0 --sigma 3 --sigma_v 0.05 --cauchy_c $C --workers 22 --ids ../feats/fs14_unknown.txt --restrict_tracks $T --out ../feats/fsR${C}_$T.csv --calib_out ../feats/fsR_calib_tmp.json > /dev/null
  done
  python -u heldout.py --mode eval --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz" --ret_diag ../feats/ret_fs_val_diag.csv --share_thr $THR --tracks $H --preds ../feats/fsR${C}_2025_hungarian.csv,../feats/fsR${C}_2025_canadian.csv,../feats/fsR${C}_2025_austrian.csv --priors ../feats/priors_val.pkl --out ../feats/fsR${C}_cluster.csv > /dev/null
  echo "[grid] cauchy_c $C done"
done
python - << 'EOF'
import glob, json, numpy as np, pandas as pd
w = pd.read_csv("../feats/w_ho.csv").set_index("clip_id").w
rows = []
for f in sorted(glob.glob("../feats/fsR*_cluster_scores.csv")):
    c = float(f.split("fsR")[1].split("_")[0])
    sc = pd.read_csv(f).set_index("clip_id"); ww = w.reindex(sc.index).fillna(0).to_numpy()
    ok = sc.track_ok.to_numpy(bool)
    rows.append(dict(cauchy_c=c, score=sc.score.mean(), score_w=np.average(sc.score, weights=ww),
                     start_gt100_w=np.average((sc.e_start_m > 100) & ok, weights=ww),
                     s_start_w=np.average(sc.s_start, weights=ww), s_span_w=np.average(sc.s_span, weights=ww)))
t = pd.DataFrame(rows).sort_values("score_w", ascending=False)
print("\n==== held-out heading loss (full-circuit simulation; 0 = squared error = fs14) ====")
print(t.round(4).to_string(index=False))
json.dump({"cauchy_c": float(t.iloc[0].cauchy_c)}, open("../feats/robust_best.json", "w"))
print(f"[v19] best cauchy_c {t.iloc[0].cauchy_c}  ({t.iloc[0].score_w - t[t.cauchy_c == 0].score_w.iloc[0]:+.4f} weighted vs squared error)")
EOF
C=$(python -c "import json; print(json.load(open('../feats/robust_best.json'))['cauchy_c'])")

echo "===== C. test files ====="
if [ "$C" != "0.0" ]; then
  for T in 2025_dutch 2025_miami 2025_são_paulo; do
    python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --yaw_dir ../feats/yaw_ens --gain 1.0 --sigma 3 --sigma_v 0.05 --cauchy_c $C --workers 22 --ids ../feats/ho_v15_test_unknown.txt --restrict_tracks $T --out ../feats/ho_v19test_$T.csv | tail -1
  done
  TP=../feats/ho_v19test_2025_dutch.csv,../feats/ho_v19test_2025_miami.csv,../feats/ho_v19test_2025_são_paulo.csv
  python -u heldout.py --mode test --data_dir ../data --emb "../feats/emb_cpu_validation_s*of3.npz" --ret_diag ../subs/sub_retrieval_cpu_v3_diag.csv --share_thr $THR --tracks $TT --preds $TP --out ../subs/sub_heldout_cluster_v19.csv | grep -E "assignment|agrees|wrote" || true
  python -u heldout_bank.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/yaw_ens --gain 1.0 --cluster_csv ../subs/sub_heldout_cluster_v19.csv --tracks $TT --preds $TP --config ../feats/fs14_bank_best.json --out ../subs/sub_heldout_bank_v19.csv | grep -E "changed"
  python -u retrieve.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --bank "../feats/emb_cpu_train_s*of4.npz" --query "../feats/emb_cpu_validation_s*of3.npz" --unknown_rule share --unknown_thr $JTHR --end_mode joint --fallback_csv ../subs/sub_heldout_bank_v19.csv --out ../subs/tmp_v19.csv | tail -1
  python -u speed_span.py --mode test --priors ../feats/priors_full.pkl --pred ../subs/tmp_v19.csv --yaw_dir ../feats/yaw_ens --seen_cfg ../feats/ss_w0.75.json --heldout_cfg ../feats/ss_off.json --heldout_csv ../subs/sub_heldout_bank_v19.csv --out ../subs/sub_v19.csv | tail -1
  python - << 'EOF'
import pandas as pd
s = pd.read_csv("../subs/sub_v19.csv", encoding="utf-8").set_index("clip_id")
v = pd.read_csv("../subs/sub_v19s.csv", encoding="utf-8").set_index("clip_id")
b = pd.read_csv("../subs/sub_v16b_w0.75.csv", encoding="utf-8").set_index("clip_id")
moved = (v.fraction_start - b.fraction_start.reindex(v.index)).abs() > 1e-6
s.loc[moved[moved].index] = v.loc[moved[moved].index].values
s.reset_index().to_csv("../subs/sub_v19b.csv", index=False, encoding="utf-8")
print(f"[v19b] = v19 + {int(moved.sum())} seen-bank moves")
EOF
else
  echo "[v19] squared error stays best: no held-out redo (sub_v19s.csv is the only new file)"
fi
echo "[v19] done"
EOP
