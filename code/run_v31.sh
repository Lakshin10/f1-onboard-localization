#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v31
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v31 (CPU): Depth Anything 3 camera-pose yaw in the held-out matcher.
#   d3   = DA3 yaw (c60), clips without DA3 keep our 6-model yaw
#   d3g  = same, scaled by DA3's fitted gain
#   avg  = 0.5 * (DA3 * gain + our 6-model yaw)
#   speed always from the audio ensemble; baseline fsFe6g100 (v29); new sub only if +0.002 weighted
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
TT=2025_dutch,2025_miami,2025_são_paulo
THR=$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['share'])")
echo "===== 0. DA3 probe table and yaw dirs ====="
python - << 'EOF'
import json
for f in ["../feats/da3/fit_probe.json", "../feats/da3/fit_all.json"]:
    d = json.load(open(f)); print(f)
    for g, r in d.items():
        print(f"  {g:7s} n={r['n']:5d} sign {r['sign']:+.0f} gain {r['gain']:+.3f}")
        for k, v in r.items():
            if isinstance(v, list): print(f"      {k:22s} head_rms med {v[0]:6.2f}  p90 {v[1]:6.2f}  end_err med {v[2]:6.2f}")
EOF
python - << 'EOF'
import glob, json, os, numpy as np
gain = abs(json.load(open("../feats/da3/fit_all.json"))["c60"]["gain"])
for ours, da3, tag in [("../feats/yaw_mix3_h", "../feats/da3/c60_yaw", "_h"), ("../feats/yaw_mix3", "../feats/da3_test/c60_yaw", "")]:
    outs = {k: f"../feats/yaw_{k}{tag}" for k in ["d3", "d3g", "avg"]}
    for o in outs.values(): os.makedirs(o, exist_ok=True)
    n = m = 0
    for f in glob.glob(ours + "/*.npz"):
        c = os.path.basename(f); z = dict(np.load(f)); g = os.path.join(da3, c); n += 1
        if os.path.exists(g):
            y = np.load(g)["yaw"]; k = min(len(y), len(z["yaw"])); m += 1
            for key, val in [("d3", y[:k]), ("d3g", gain * y[:k]), ("avg", 0.5 * (gain * y[:k] + z["yaw"][:k]))]:
                zz = dict(z); zz["yaw"] = np.concatenate([val, z["yaw"][k:]]); np.savez_compressed(os.path.join(outs[key], c), **zz)
        else:
            for o in outs.values(): np.savez_compressed(os.path.join(o, c), **z)
    print(f"[v31] {tag or 'test'}: {n} clips, {m} with DA3 yaw (gain {gain:.3f})", flush=True)
EOF

echo "===== 1. held-out simulation grid ====="
# name:yawdir:gain:cauchy:sigma_v
for R in d3:yaw_d3_h:1.0:15:0.05 d3g:yaw_d3g_h:1.0:15:0.05 avg:yaw_avg_h:1.0:15:0.05; do
  IFS=: read N Y G C V <<< "$R"
  if [ -f ../feats/fsH${N}_cluster_scores.csv ]; then echo "[grid] $N already done"; continue; fi
  for T in 2025_hungarian 2025_canadian 2025_austrian; do
    python -u match.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --yaw_dir ../feats/$Y --gain $G --sigma 3 --sigma_v $V --cauchy_c $C --workers 22 --ids ../feats/fs14_unknown.txt --restrict_tracks $T --out ../feats/fsH${N}_$T.csv --calib_out ../feats/fsH_calib_tmp.json > /dev/null < /dev/null
  done
  python -u heldout.py --mode eval --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz" --ret_diag ../feats/ret_fs_val_diag.csv --share_thr $THR --tracks $H --preds ../feats/fsH${N}_2025_hungarian.csv,../feats/fsH${N}_2025_canadian.csv,../feats/fsH${N}_2025_austrian.csv --priors ../feats/priors_val.pkl --out ../feats/fsH${N}_cluster.csv < /dev/null > /dev/null
  echo "[grid] $N done"
done
python - << 'EOF'
import json, numpy as np, pandas as pd
w = pd.read_csv("../feats/w_ho.csv").set_index("clip_id").w; rows = []
cfg = {"fsFe6g100": ("yaw_mix3", 1.0, 15, 0.05), "fsHd3": ("yaw_d3", 1.0, 15, 0.05), "fsHd3g": ("yaw_d3g", 1.0, 15, 0.05), "fsHavg": ("yaw_avg", 1.0, 15, 0.05)}
for n in ["fsEa05"] + list(cfg) + ["fsEorc"]:
    sc = pd.read_csv(f"../feats/{n}_cluster_scores.csv").set_index("clip_id"); ww = w.reindex(sc.index).fillna(0).to_numpy(); ok = sc.track_ok.to_numpy(bool)
    rows.append(dict(run=n, score=sc.score.mean(), score_w=np.average(sc.score, weights=ww), track_acc=sc.track_ok.mean(),
                     start_gt100=((sc.e_start_m > 100) & ok).mean(), start_med=sc.e_start_m[ok].median(), span_med=sc.e_span_m[ok].median(),
                     s_span=sc.s_span[ok].mean(), s_path=sc.s_path[ok].mean()))
t = pd.DataFrame(rows)
print("\n==== held-out simulation: fsEa05 = v28 | fsFe6g100 = v29 | fsH* = v31 DA3 yaw | fsEorc = TRUE yaw ====")
print(t.round(4).to_string(index=False))
b = t[t.run.isin(list(cfg))].sort_values("score_w").iloc[-1]
y, g, c, v = cfg[b.run]
base = t[t.run == "fsFe6g100"].score_w.iloc[0]
if b.run != "fsFe6g100" and b.score_w - base < 0.002: b = t[t.run == "fsFe6g100"].iloc[0]; y, g, c, v = cfg[b.run]
json.dump({"run": b.run, "yaw": y, "gain": g, "cauchy": c, "sigma_v": v}, open("../feats/v31_best.json", "w"))
print(f"[v31] best {b.run} (yaw {y}, gain {g}, cauchy {c}, sigma_v {v}): {b.score_w:.4f} weighted, {b.score_w - base:+.4f} vs v29 (needs +0.002)")
EOF
N=$(python -c "import json; print(json.load(open('../feats/v31_best.json'))['run'])")
Y=$(python -c "import json; print(json.load(open('../feats/v31_best.json'))['yaw'])")
G=$(python -c "import json; print(json.load(open('../feats/v31_best.json'))['gain'])")
C=$(python -c "import json; print(json.load(open('../feats/v31_best.json'))['cauchy'])")
V=$(python -c "import json; print(json.load(open('../feats/v31_best.json'))['sigma_v'])")
if [ "$N" = "fsFe6g100" ]; then echo "[v31] nothing beat v29 by +0.002 -> no new held-out submission"; echo "[v31] done"; exit 0; fi
P=../feats/${N}_2025_hungarian.csv,../feats/${N}_2025_canadian.csv,../feats/${N}_2025_austrian.csv
python -u heldout_bank.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --emb "../feats/emb_cpu_train_s*of4.npz" --yaw_dir ../feats/${Y}_h --gain $G --cluster_csv ../feats/${N}_cluster.csv --tracks $H --preds $P --ratio 2 --inl_s 0.5 --out ../feats/fsH_bank.csv < /dev/null | grep -E "best:" || true
echo "(v29 bank: flip round 3 0.8469)"

echo "===== 2. test -> sub_v31 ====="
for T in 2025_dutch 2025_miami 2025_são_paulo; do
  python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --yaw_dir ../feats/$Y --gain $G --sigma 3 --sigma_v $V --cauchy_c $C --workers 22 --ids ../feats/ho_v15_test_unknown.txt --restrict_tracks $T --out ../feats/ho_v31test_$T.csv < /dev/null | tail -1
done
TP=../feats/ho_v31test_2025_dutch.csv,../feats/ho_v31test_2025_miami.csv,../feats/ho_v31test_2025_são_paulo.csv
python -u heldout.py --mode test --data_dir ../data --emb "../feats/emb_cpu_validation_s*of3.npz" --ret_diag ../subs/sub_retrieval_cpu_v3_diag.csv --share_thr $THR --tracks $TT --preds $TP --out ../subs/sub_heldout_cluster_v31.csv < /dev/null | grep -E "assignment|agrees" || true
python -u heldout_bank.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/$Y --gain $G --cluster_csv ../subs/sub_heldout_cluster_v31.csv --tracks $TT --preds $TP --config ../feats/fsH_bank_best.json --out ../subs/sub_heldout_bank_v31.csv < /dev/null | grep -E "changed" || true
python - << 'EOF'
import pandas as pd
seen = pd.read_csv("../subs/ret_ftall_test.csv", encoding="utf-8").set_index("clip_id")
ho = pd.read_csv("../subs/sub_heldout_bank_v31.csv", encoding="utf-8").set_index("clip_id")
out = seen.copy(); out.loc[ho.index, ho.columns] = ho.values
out.reset_index().to_csv("../subs/tmp_v31.csv", index=False, encoding="utf-8")
EOF
python -u speed_span.py --mode test --priors ../feats/priors_full.pkl --pred ../subs/tmp_v31.csv --yaw_dir ../feats/yaw_fused2 --seen_cfg ../feats/ss_w0.5.json --heldout_cfg ../feats/ss_off.json --heldout_csv ../subs/sub_heldout_bank_v31.csv --out ../subs/sub_v31.csv < /dev/null | tail -1
python - << 'EOF'
import pandas as pd
a = pd.read_csv("../subs/sub_v29.csv").set_index("clip_id"); b = pd.read_csv("../subs/sub_v31.csv").set_index("clip_id").reindex(a.index)
print(f"[v31] rows {len(b)}; clips whose fraction_start changed by >0.01 vs v29: {(abs(a.fraction_start - b.fraction_start) > 0.01).sum()}")
EOF
echo "[v31] done"
EOP
