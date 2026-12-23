#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_mbr
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v10: score-aware (minimum-Bayes-risk) decoding for the held-out matcher on top of the best
# v8 setting, + the seen-circuit joint alignment (run_joint.sh) -> subs/sub_v10.csv.
# Needs: ../feats/${BASE}grid/best.json (run_v8.sh) and ../feats/ret_joint_val_thr.json (run_joint.sh).
# Env: TAG (v10)  BASE (v8)  YAW (../feats/yaw_learned12)
{ echo "export TAG=${TAG:-v10} BASE=${BASE:-v8} YAW=${YAW:-../feats/yaw_learned12}"; cat << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
mkdir -p ../feats/${TAG}grid
G=$(python -c "import json; print(json.load(open('../feats/${BASE}grid/best.json'))['gain'])")
S=$(python -c "import json; print(json.load(open('../feats/${BASE}grid/best.json'))['sigma'])")
V=$(python -c "import json; print(json.load(open('../feats/${BASE}grid/best.json'))['sigma_v'])")
echo "[$TAG] base $BASE: gain $G sigma $S sigma_v $V ; yaw $YAW"

echo "===== STAGE 1: mbr_tau grid (oracle circuit, lap-sim profiles) ====="
for M in 0 0.3 1 3 10; do
  echo "[grid] mbr_tau $M"
  python -u match.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --yaw_dir $YAW \
     --ids ../data/val_ids.txt --gain $G --sigma $S --sigma_v $V --mbr_tau $M --force_sim all --oracle_track \
     --out ../feats/${TAG}grid/m${M}.csv --calib_out ../feats/${TAG}grid/calib_tmp.json --workers 22 \
     | grep -E "SCORE  plain" | head -1
done
python - << 'EOF'
import glob, json, os, pandas as pd
TAG = os.environ["TAG"]
H = {"2025_hungarian", "2025_canadian", "2025_austrian"}
rows = []
for f in sorted(glob.glob(f"../feats/{TAG}grid/m*_scores.csv")):
    sc = pd.read_csv(f); m = float(f.split("/")[-1][1:-len("_scores.csv")])
    ho = sc[sc.track.isin(H)]
    rows.append(dict(mbr_tau=m, score_all=sc.score.mean(), score_ho3=ho.score.mean(),
                     start_med=sc.e_start_m.median(), start_mean=sc.e_start_m.mean(),
                     start_gt100=(sc.e_start_m > 100).mean(), span_med=sc.e_span_m.median(),
                     span_mean=sc.e_span_m.mean(), s_start=sc.s_start.mean(), s_span=sc.s_span.mean(),
                     s_path=sc.s_path.mean()))
t = pd.DataFrame(rows); t["select"] = 0.5 * (t.score_all + t.score_ho3)
t = t.sort_values("select", ascending=False)
print(f"\n==== {TAG} mbr grid (true circuit given, lap-sim profiles; mbr_tau 0 = best match) ====")
print(t.round(3).to_string(index=False))
json.dump({"mbr_tau": float(t.iloc[0].mbr_tau)}, open(f"../feats/{TAG}grid/best.json", "w"))
print(f"\n[{TAG}] best mbr_tau: {t.iloc[0].mbr_tau}")
EOF
M=$(python -c "import json; print(json.load(open('../feats/${TAG}grid/best.json'))['mbr_tau'])")
THR=$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['share'])")
MOPT="--yaw_dir $YAW --gain $G --sigma $S --sigma_v $V --mbr_tau $M --workers 22"

echo "===== STAGE 2a: simulated held-out circuits ====="
python -u heldout.py --mode eval --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz" --ret_diag ../feats/ret_cpu3_val_diag.csv --share_thr $THR --unknown_ids_out ../feats/ho_${TAG}_val_unknown.txt
for T in 2025_hungarian 2025_canadian 2025_austrian; do
  python -u match.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl $MOPT --ids ../feats/ho_${TAG}_val_unknown.txt --restrict_tracks $T --out ../feats/ho_${TAG}val_$T.csv --calib_out ../feats/${TAG}grid/calib_tmp.json > /dev/null
done
python -u heldout.py --mode eval --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz" --ret_diag ../feats/ret_cpu3_val_diag.csv --share_thr $THR --tracks 2025_hungarian,2025_canadian,2025_austrian --preds ../feats/ho_${TAG}val_2025_hungarian.csv,../feats/ho_${TAG}val_2025_canadian.csv,../feats/ho_${TAG}val_2025_austrian.csv --priors ../feats/priors_val.pkl --out ../feats/ho_${TAG}val_cluster.csv | grep -A8 "held-out pipeline" || true
echo "(v7 on the same clips: 0.7063)"

echo "===== STAGE 2b: TEST held-out circuits ====="
python -u heldout.py --mode test --data_dir ../data --emb "../feats/emb_cpu_validation_s*of3.npz" --ret_diag ../subs/sub_retrieval_cpu_v3_diag.csv --share_thr $THR --unknown_ids_out ../feats/ho_${TAG}_test_unknown.txt
for T in 2025_dutch 2025_miami 2025_são_paulo; do
  python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl $MOPT --ids ../feats/ho_${TAG}_test_unknown.txt --restrict_tracks $T --out ../feats/ho_${TAG}test_$T.csv | tail -1
done
python -u heldout.py --mode test --data_dir ../data --emb "../feats/emb_cpu_validation_s*of3.npz" --ret_diag ../subs/sub_retrieval_cpu_v3_diag.csv --share_thr $THR --tracks 2025_dutch,2025_miami,2025_são_paulo --preds ../feats/ho_${TAG}test_2025_dutch.csv,../feats/ho_${TAG}test_2025_miami.csv,../feats/ho_${TAG}test_2025_são_paulo.csv --out ../subs/sub_heldout_cluster_${TAG}.csv | grep -E "assignment|agrees|wrote" || true

echo "===== STAGE 3: seen circuits with the joint alignment + these held-out rows ====="
JT=../feats/ret_joint_val_thr.json; [ -f $JT ] || JT=../feats/ret_cpu3_val_thr.json
ENDM=$(python -c "import json; print(json.load(open('$JT'))['end_mode'])")
echo "[$TAG] seen-circuit end_mode $ENDM (from $JT)"
python -u retrieve.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --bank "../feats/emb_cpu_train_s*of4.npz" --query "../feats/emb_cpu_validation_s*of3.npz" --unknown_rule share --unknown_thr $THR --end_mode $ENDM --fallback_csv ../subs/sub_heldout_cluster_${TAG}.csv --out ../subs/sub_${TAG}.csv | tail -4
echo "[$TAG] done"
EOP
} | /scratch/ln2614/f1/ctr.sh
