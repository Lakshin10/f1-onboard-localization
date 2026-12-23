#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v29
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v29: cheap YAW improvements for held-out circuits (yaw oracle showed +0.038 headroom)
#   yaw6 = average of flow ensemble (3) and audio ensemble (3) yaw; speed stays audio ensemble
#   gain = per-step yaw scale; held-out validation says predictions are ~5% too large (lsq gain 0.94-0.95)
#   grid vs fsEa05 (0.8332): ens3 g0.95 | ens6 g1.0 | ens6 g0.95 | ens6 g0.95 cauchy 10 / 25
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
TT=2025_dutch,2025_miami,2025_são_paulo
THR=$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['share'])")
echo "===== 0. 6-model yaw (flow ens + audio ens), audio-ensemble speed ====="
python -u ens_yaw.py --dirs ../feats/yaw_ens_h,../feats/yaw_aens --out_dir ../feats/yaw_y6_h --min_models 1 | tail -1
python -u mix_yaw.py --yaw_dir ../feats/yaw_y6_h --speed_dir ../feats/yaw_aens --out_dir ../feats/yaw_mix3_h
python -u ens_yaw.py --dirs ../feats/yaw_ens,../feats/yaw_aens --out_dir ../feats/yaw_y6 --min_models 1 | tail -1
python -u mix_yaw.py --yaw_dir ../feats/yaw_y6 --speed_dir ../feats/yaw_aens --out_dir ../feats/yaw_mix3

echo "===== 1. held-out simulation grid ====="
# name:yawdir:gain:cauchy
for R in e3g95:yaw_mix2_h:0.95:15 e6g100:yaw_mix3_h:1.0:15 e6g95:yaw_mix3_h:0.95:15 e6g95c10:yaw_mix3_h:0.95:10 e6g95c25:yaw_mix3_h:0.95:25; do
  IFS=: read N Y G C <<< "$R"
  if [ -f ../feats/fsF${N}_cluster_scores.csv ]; then echo "[grid] $N already done"; continue; fi
  for T in 2025_hungarian 2025_canadian 2025_austrian; do
    python -u match.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --yaw_dir ../feats/$Y --gain $G --sigma 3 --sigma_v 0.05 --cauchy_c $C --workers 22 --ids ../feats/fs14_unknown.txt --restrict_tracks $T --out ../feats/fsF${N}_$T.csv --calib_out ../feats/fsF_calib_tmp.json > /dev/null < /dev/null
  done
  python -u heldout.py --mode eval --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz" --ret_diag ../feats/ret_fs_val_diag.csv --share_thr $THR --tracks $H --preds ../feats/fsF${N}_2025_hungarian.csv,../feats/fsF${N}_2025_canadian.csv,../feats/fsF${N}_2025_austrian.csv --priors ../feats/priors_val.pkl --out ../feats/fsF${N}_cluster.csv < /dev/null > /dev/null
  echo "[grid] $N done"
done
python - << 'EOF'
import json, numpy as np, pandas as pd
w = pd.read_csv("../feats/w_ho.csv").set_index("clip_id").w; rows = []
cfg = {"fsEa05": ("yaw_mix2", 1.0, 15), "fsFe3g95": ("yaw_mix2", 0.95, 15), "fsFe6g100": ("yaw_mix3", 1.0, 15),
       "fsFe6g95": ("yaw_mix3", 0.95, 15), "fsFe6g95c10": ("yaw_mix3", 0.95, 10), "fsFe6g95c25": ("yaw_mix3", 0.95, 25)}
for n in ["fsEa05"] + [k for k in cfg if k != "fsEa05"] + ["fsEorc"]:
    sc = pd.read_csv(f"../feats/{n}_cluster_scores.csv").set_index("clip_id"); ww = w.reindex(sc.index).fillna(0).to_numpy(); ok = sc.track_ok.to_numpy(bool)
    rows.append(dict(run=n, score=sc.score.mean(), score_w=np.average(sc.score, weights=ww), track_acc=sc.track_ok.mean(),
                     start_gt100=((sc.e_start_m > 100) & ok).mean(), start_med=sc.e_start_m[ok].median(), span_med=sc.e_span_m[ok].median(),
                     s_span=sc.s_span[ok].mean(), s_path=sc.s_path[ok].mean()))
t = pd.DataFrame(rows)
print("\n==== held-out simulation: fsEa05 = v28 (3-model yaw, gain 1, c15) | fsF* = v29 grid | fsEorc = TRUE yaw ====")
print(t.round(4).to_string(index=False))
b = t[t.run.isin(list(cfg))].sort_values("score_w").iloc[-1]
y, g, c = cfg[b.run]
json.dump({"run": b.run, "yaw": y, "gain": g, "cauchy": c}, open("../feats/v29_best.json", "w"))
base = t[t.run == "fsEa05"].score_w.iloc[0]
print(f"[v29] best {b.run} (yaw {y}, gain {g}, cauchy {c}): {b.score_w:.4f} weighted, {b.score_w - base:+.4f} vs v28")
EOF
N=$(python -c "import json; print(json.load(open('../feats/v29_best.json'))['run'])")
Y=$(python -c "import json; print(json.load(open('../feats/v29_best.json'))['yaw'])")
G=$(python -c "import json; print(json.load(open('../feats/v29_best.json'))['gain'])")
C=$(python -c "import json; print(json.load(open('../feats/v29_best.json'))['cauchy'])")
if [ "$N" = "fsEa05" ]; then echo "[v29] nothing beat v28 -> no new submission"; echo "[v29] done"; exit 0; fi
P=../feats/${N}_2025_hungarian.csv,../feats/${N}_2025_canadian.csv,../feats/${N}_2025_austrian.csv
python -u heldout_bank.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --emb "../feats/emb_cpu_train_s*of4.npz" --yaw_dir ../feats/${Y}_h --gain $G --cluster_csv ../feats/${N}_cluster.csv --tracks $H --preds $P --ratio 2 --inl_s 0.5 --out ../feats/fsF_bank.csv < /dev/null | grep -E "best:" || true
echo "(v28 bank: flip round 3 0.8444)"

echo "===== 2. test -> sub_v29 ====="
for T in 2025_dutch 2025_miami 2025_são_paulo; do
  python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --yaw_dir ../feats/$Y --gain $G --sigma 3 --sigma_v 0.05 --cauchy_c $C --workers 22 --ids ../feats/ho_v15_test_unknown.txt --restrict_tracks $T --out ../feats/ho_v29test_$T.csv < /dev/null | tail -1
done
TP=../feats/ho_v29test_2025_dutch.csv,../feats/ho_v29test_2025_miami.csv,../feats/ho_v29test_2025_são_paulo.csv
python -u heldout.py --mode test --data_dir ../data --emb "../feats/emb_cpu_validation_s*of3.npz" --ret_diag ../subs/sub_retrieval_cpu_v3_diag.csv --share_thr $THR --tracks $TT --preds $TP --out ../subs/sub_heldout_cluster_v29.csv < /dev/null | grep -E "assignment|agrees" || true
python -u heldout_bank.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/$Y --gain $G --cluster_csv ../subs/sub_heldout_cluster_v29.csv --tracks $TT --preds $TP --config ../feats/fsF_bank_best.json --out ../subs/sub_heldout_bank_v29.csv < /dev/null | grep -E "changed" || true
python - << 'EOF'
import pandas as pd
seen = pd.read_csv("../subs/ret_ftall_test.csv", encoding="utf-8").set_index("clip_id")
ho = pd.read_csv("../subs/sub_heldout_bank_v29.csv", encoding="utf-8").set_index("clip_id")
out = seen.copy(); out.loc[ho.index, ho.columns] = ho.values
out.reset_index().to_csv("../subs/tmp_v29.csv", index=False, encoding="utf-8")
EOF
python -u speed_span.py --mode test --priors ../feats/priors_full.pkl --pred ../subs/tmp_v29.csv --yaw_dir ../feats/yaw_fused2 --seen_cfg ../feats/ss_w0.5.json --heldout_cfg ../feats/ss_off.json --heldout_csv ../subs/sub_heldout_bank_v29.csv --out ../subs/sub_v29.csv < /dev/null | tail -1
python - << 'EOF'
import pandas as pd
a = pd.read_csv("../subs/sub_v28.csv").set_index("clip_id"); b = pd.read_csv("../subs/sub_v29.csv").set_index("clip_id").reindex(a.index)
print(f"[v29] rows {len(b)}; clips whose fraction_start changed by >0.01 vs v28: {(abs(a.fraction_start - b.fraction_start) > 0.01).sum()}")
EOF
echo "[v29] done"
EOP
