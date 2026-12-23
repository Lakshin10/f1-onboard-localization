#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v37
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v37 (CPU): wider speed-scale range in the held-out matcher.
# Test diagnosis: cluster 2 (311 Sao Paulo clips) sits at the LOWER bound of the lap-sim speed scale (alpha 0.82) for 51% of
# clips (a slower session, e.g. wet/SC) and 40% fit badly; other clusters have 16-23% of clips at a bound.
#  1. simulation: alpha_sim 0.82-1.18 (v29) vs 0.70-1.25 vs 0.60-1.30
#  2. test with the WIDEST range whose simulation score is >= v29 - 0.001: matcher -> naming -> bank (re-tuned) ->
#     per-cluster diagnostics (does cluster 2 fit better?) -> sub_v37 = v33b with these held-out rows
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
TT=2025_dutch,2025_miami,2025_são_paulo
THR=$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['share'])")
echo "===== 1. simulation: speed-scale range ====="
for R in a70:0.70,1.25,28 a60:0.60,1.30,36; do
  N=${R%%:*}; AR=${R#*:}
  if [ -f ../feats/fsL${N}_cluster_scores.csv ]; then echo "[grid] $N already done"; continue; fi
  for T in 2025_hungarian 2025_canadian 2025_austrian; do
    python -u match.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --yaw_dir ../feats/yaw_mix3_h --gain 1.0 --sigma 3 --sigma_v 0.05 --cauchy_c 15 --alpha_sim $AR --workers 22 --ids ../feats/fs14_unknown.txt --restrict_tracks $T --out ../feats/fsL${N}_$T.csv --calib_out ../feats/fsL_calib_tmp.json > /dev/null < /dev/null
  done
  python -u heldout.py --mode eval --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz" --ret_diag ../feats/ret_fs_val_diag.csv --share_thr $THR --tracks $H --preds ../feats/fsL${N}_2025_hungarian.csv,../feats/fsL${N}_2025_canadian.csv,../feats/fsL${N}_2025_austrian.csv --priors ../feats/priors_val.pkl --out ../feats/fsL${N}_cluster.csv < /dev/null > /dev/null
  echo "[grid] $N done"
done
python - << 'EOF'
import json, numpy as np, pandas as pd
w = pd.read_csv("../feats/w_ho.csv").set_index("clip_id").w; rows = []
rng = {"fsFe6g100": (0.82, 1.18), "fsLa70": (0.70, 1.25), "fsLa60": (0.60, 1.30)}
for n, (lo, hi) in rng.items():
    sc = pd.read_csv(f"../feats/{n}_cluster_scores.csv").set_index("clip_id"); ww = w.reindex(sc.index).fillna(0).to_numpy(); ok = sc.track_ok.to_numpy(bool)
    al = pd.concat([pd.read_csv(f"../feats/{n}_{t}_diag.csv") for t in ["2025_hungarian", "2025_canadian", "2025_austrian"]]).alpha
    rows.append(dict(run=n, range=f"{lo}-{hi}", score=sc.score.mean(), score_w=np.average(sc.score, weights=ww),
                     start_gt100=((sc.e_start_m > 100) & ok).mean(), start_med=sc.e_start_m[ok].median(), span_med=sc.e_span_m[ok].median(),
                     s_span=sc.s_span[ok].mean(), s_path=sc.s_path[ok].mean(), alpha_at_bound_pct=100 * ((al < lo + 0.02) | (al > hi - 0.02)).mean()))
t = pd.DataFrame(rows); print(t.round(4).to_string(index=False))
base = t.score_w.iloc[0]; ok = t[t.score_w >= base - 0.001]
pick = ok.iloc[-1].run
json.dump({"run": pick, "range": {"fsFe6g100": "0.82,1.18,19", "fsLa70": "0.70,1.25,28", "fsLa60": "0.60,1.30,36"}[pick]}, open("../feats/v37_pick.json", "w"))
print(f"[v37] widest range not worse than v29 in simulation: {pick}")
EOF
N=$(python -c "import json; print(json.load(open('../feats/v37_pick.json'))['run'])")
AR=$(python -c "import json; print(json.load(open('../feats/v37_pick.json'))['range'])")
if [ "$N" = "fsFe6g100" ]; then echo "[v37] wider ranges hurt the simulation -> stop"; echo "[v37] done"; exit 0; fi
P=../feats/${N}_2025_hungarian.csv,../feats/${N}_2025_canadian.csv,../feats/${N}_2025_austrian.csv
python -u heldout_bank.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --emb "../feats/emb_cpu_train_s*of4.npz" --yaw_dir ../feats/yaw_mix3_h --gain 1.0 --cluster_csv ../feats/${N}_cluster.csv --tracks $H --preds $P --ratio 2 --inl_s 0.5 --out ../feats/fsL_bank.csv < /dev/null | grep -E "best:" || true
echo "(v29 bank: 0.8469)"
echo "===== 2. test with speed-scale range $AR ====="
for T in 2025_dutch 2025_miami 2025_são_paulo; do
  python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --yaw_dir ../feats/yaw_mix3 --gain 1.0 --sigma 3 --sigma_v 0.05 --cauchy_c 15 --alpha_sim $AR --workers 22 --ids ../feats/ho_v15_test_unknown.txt --restrict_tracks $T --out ../feats/ho_v37test_$T.csv < /dev/null | tail -1
done
TP=../feats/ho_v37test_2025_dutch.csv,../feats/ho_v37test_2025_miami.csv,../feats/ho_v37test_2025_são_paulo.csv
python -u heldout.py --mode test --data_dir ../data --emb "../feats/emb_cpu_validation_s*of3.npz" --ret_diag ../subs/sub_retrieval_cpu_v3_diag.csv --share_thr $THR --tracks $TT --preds $TP --out ../subs/sub_heldout_cluster_v37.csv < /dev/null | grep -E "assignment|agrees" || true
python -u heldout_bank.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/yaw_mix3 --gain 1.0 --cluster_csv ../subs/sub_heldout_cluster_v37.csv --tracks $TT --preds $TP --config ../feats/fsL_bank_best.json --out ../subs/sub_heldout_bank_v37.csv < /dev/null | grep -E "changed" || true
echo "===== 3. per-cluster check (compare cluster 2 with v29: alpha at bound 51%, rmse > 15 deg 39.5%) ====="
python -u diag_clusters.py --tag v37 --ho_csv ../subs/sub_heldout_bank_v33b.csv < /dev/null | sed -n '/==== 1/,/==== 2/p'
python - << 'EOF'
import pandas as pd
s = pd.read_csv("../subs/sub_v33b.csv", encoding="utf-8").set_index("clip_id")
keep = pd.read_csv("../subs/sub_heldout_bank_v33b.csv", encoding="utf-8").clip_id
h = pd.read_csv("../subs/sub_heldout_bank_v37.csv", encoding="utf-8").set_index("clip_id").reindex(keep)
s.loc[h.index, h.columns] = h.values
s.reset_index().to_csv("../subs/sub_v37.csv", index=False, encoding="utf-8")
old = pd.read_csv("../subs/sub_v33b.csv", encoding="utf-8").set_index("clip_id").reindex(h.index)
print(f"[v37] sub_v37.csv written; held-out clips: track changed {(old.track != h.track).sum()}, start moved > 0.005 lap {(abs(old.fraction_start - h.fraction_start) > 0.005).sum()} of {len(h)}")
EOF
echo "[v37] done"
EOP
