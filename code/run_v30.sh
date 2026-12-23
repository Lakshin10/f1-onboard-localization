#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v30
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v30 (CPU, parallel to the DA3 job):
#   a. seen span weight 0.75 with the better fused2 speed (public chose 0.5 with the old flow speed) -> sub_v29_w0.75
#   b. held-out fine grid around v29's best (6-model yaw, gain 1.0, sigma_v 0.05, cauchy 15 = fsFe6g100):
#      gain 1.05 | sigma_v 0.03 / 0.04 | cauchy 20; new sub only if it beats fsFe6g100
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
TT=2025_dutch,2025_miami,2025_são_paulo
THR=$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['share'])")
echo "===== a. sub_v29_w0.75: seen span weight 0.75 with fused2 speed ====="
python -u speed_span.py --mode test --priors ../feats/priors_full.pkl --pred ../subs/tmp_v29.csv --yaw_dir ../feats/yaw_fused2 --seen_cfg ../feats/ss_w0.75.json --heldout_cfg ../feats/ss_off.json --heldout_csv ../subs/sub_heldout_bank_v29.csv --out ../subs/sub_v29_w0.75.csv < /dev/null | tail -1

echo "===== 1. held-out simulation grid ====="
# name:yawdir:gain:cauchy:sigma_v
for R in g105:yaw_mix3_h:1.05:15:0.05 v03:yaw_mix3_h:1.0:15:0.03 v04:yaw_mix3_h:1.0:15:0.04 c20:yaw_mix3_h:1.0:20:0.05; do
  IFS=: read N Y G C V <<< "$R"
  if [ -f ../feats/fsG${N}_cluster_scores.csv ]; then echo "[grid] $N already done"; continue; fi
  for T in 2025_hungarian 2025_canadian 2025_austrian; do
    python -u match.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --yaw_dir ../feats/$Y --gain $G --sigma 3 --sigma_v $V --cauchy_c $C --workers 22 --ids ../feats/fs14_unknown.txt --restrict_tracks $T --out ../feats/fsG${N}_$T.csv --calib_out ../feats/fsG_calib_tmp.json > /dev/null < /dev/null
  done
  python -u heldout.py --mode eval --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz" --ret_diag ../feats/ret_fs_val_diag.csv --share_thr $THR --tracks $H --preds ../feats/fsG${N}_2025_hungarian.csv,../feats/fsG${N}_2025_canadian.csv,../feats/fsG${N}_2025_austrian.csv --priors ../feats/priors_val.pkl --out ../feats/fsG${N}_cluster.csv < /dev/null > /dev/null
  echo "[grid] $N done"
done
python - << 'EOF'
import json, numpy as np, pandas as pd
w = pd.read_csv("../feats/w_ho.csv").set_index("clip_id").w; rows = []
cfg = {"fsFe6g100": ("yaw_mix3", 1.0, 15, 0.05), "fsGg105": ("yaw_mix3", 1.05, 15, 0.05), "fsGv03": ("yaw_mix3", 1.0, 15, 0.03),
       "fsGv04": ("yaw_mix3", 1.0, 15, 0.04), "fsGc20": ("yaw_mix3", 1.0, 20, 0.05)}
for n in ["fsEa05", "fsFe3g95", "fsFe6g95", "fsFe6g95c10", "fsFe6g95c25"] + list(cfg) + ["fsEorc"]:
    sc = pd.read_csv(f"../feats/{n}_cluster_scores.csv").set_index("clip_id"); ww = w.reindex(sc.index).fillna(0).to_numpy(); ok = sc.track_ok.to_numpy(bool)
    rows.append(dict(run=n, score=sc.score.mean(), score_w=np.average(sc.score, weights=ww), track_acc=sc.track_ok.mean(),
                     start_gt100=((sc.e_start_m > 100) & ok).mean(), start_med=sc.e_start_m[ok].median(), span_med=sc.e_span_m[ok].median(),
                     s_span=sc.s_span[ok].mean(), s_path=sc.s_path[ok].mean()))
t = pd.DataFrame(rows)
print("\n==== held-out simulation: fsEa05 = v28 | fsF* = v29 grid (fsFe6g100 = v29 best) | fsG* = v30 grid | fsEorc = TRUE yaw ====")
print(t.round(4).to_string(index=False))
b = t[t.run.isin(list(cfg))].sort_values("score_w").iloc[-1]
y, g, c, v = cfg[b.run]
base = t[t.run == "fsFe6g100"].score_w.iloc[0]
if b.run != "fsFe6g100" and b.score_w - base < 0.002: b = t[t.run == "fsFe6g100"].iloc[0]; y, g, c, v = cfg[b.run]
json.dump({"run": b.run, "yaw": y, "gain": g, "cauchy": c, "sigma_v": v}, open("../feats/v30_best.json", "w"))
print(f"[v30] best {b.run} (yaw {y}, gain {g}, cauchy {c}, sigma_v {v}): {b.score_w:.4f} weighted, {b.score_w - base:+.4f} vs v29 (needs +0.002)")
EOF
N=$(python -c "import json; print(json.load(open('../feats/v30_best.json'))['run'])")
Y=$(python -c "import json; print(json.load(open('../feats/v30_best.json'))['yaw'])")
G=$(python -c "import json; print(json.load(open('../feats/v30_best.json'))['gain'])")
C=$(python -c "import json; print(json.load(open('../feats/v30_best.json'))['cauchy'])")
V=$(python -c "import json; print(json.load(open('../feats/v30_best.json'))['sigma_v'])")
if [ "$N" = "fsFe6g100" ]; then echo "[v30] nothing beat v29 by +0.002 -> no new held-out submission"; echo "[v30] done"; exit 0; fi
P=../feats/${N}_2025_hungarian.csv,../feats/${N}_2025_canadian.csv,../feats/${N}_2025_austrian.csv
python -u heldout_bank.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --emb "../feats/emb_cpu_train_s*of4.npz" --yaw_dir ../feats/${Y}_h --gain $G --cluster_csv ../feats/${N}_cluster.csv --tracks $H --preds $P --ratio 2 --inl_s 0.5 --out ../feats/fsG_bank.csv < /dev/null | grep -E "best:" || true
echo "(v29 bank: flip round 3 0.8469)"

echo "===== 2. test -> sub_v30 ====="
for T in 2025_dutch 2025_miami 2025_são_paulo; do
  python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --yaw_dir ../feats/$Y --gain $G --sigma 3 --sigma_v $V --cauchy_c $C --workers 22 --ids ../feats/ho_v15_test_unknown.txt --restrict_tracks $T --out ../feats/ho_v30test_$T.csv < /dev/null | tail -1
done
TP=../feats/ho_v30test_2025_dutch.csv,../feats/ho_v30test_2025_miami.csv,../feats/ho_v30test_2025_são_paulo.csv
python -u heldout.py --mode test --data_dir ../data --emb "../feats/emb_cpu_validation_s*of3.npz" --ret_diag ../subs/sub_retrieval_cpu_v3_diag.csv --share_thr $THR --tracks $TT --preds $TP --out ../subs/sub_heldout_cluster_v30.csv < /dev/null | grep -E "assignment|agrees" || true
python -u heldout_bank.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/$Y --gain $G --cluster_csv ../subs/sub_heldout_cluster_v30.csv --tracks $TT --preds $TP --config ../feats/fsG_bank_best.json --out ../subs/sub_heldout_bank_v30.csv < /dev/null | grep -E "changed" || true
python - << 'EOF'
import pandas as pd
seen = pd.read_csv("../subs/ret_ftall_test.csv", encoding="utf-8").set_index("clip_id")
ho = pd.read_csv("../subs/sub_heldout_bank_v30.csv", encoding="utf-8").set_index("clip_id")
out = seen.copy(); out.loc[ho.index, ho.columns] = ho.values
out.reset_index().to_csv("../subs/tmp_v30.csv", index=False, encoding="utf-8")
EOF
python -u speed_span.py --mode test --priors ../feats/priors_full.pkl --pred ../subs/tmp_v30.csv --yaw_dir ../feats/yaw_fused2 --seen_cfg ../feats/ss_w0.5.json --heldout_cfg ../feats/ss_off.json --heldout_csv ../subs/sub_heldout_bank_v30.csv --out ../subs/sub_v30.csv < /dev/null | tail -1
python - << 'EOF'
import pandas as pd
a = pd.read_csv("../subs/sub_v29.csv").set_index("clip_id"); b = pd.read_csv("../subs/sub_v30.csv").set_index("clip_id").reindex(a.index)
print(f"[v30] rows {len(b)}; clips whose fraction_start changed by >0.01 vs v29: {(abs(a.fraction_start - b.fraction_start) > 0.01).sum()}")
EOF
echo "[v30] done"
EOP
