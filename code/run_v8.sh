#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v8
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v8: learned speed in the map matcher (held-out circuits).
# Env: TAG (default v8) names all outputs; YAW (default ../feats/yaw_learned12) = yaw/speed files.
#   sbatch --export=ALL,TAG=v9,YAW=../feats/yaw_seq run_v8.sh
# Stage 1: positioning grid on ALL validation clips with lap-sim speed profiles for every
#          circuit and the true circuit given (oracle) -> ~1500 clips instead of ~150, so the
#          choice of gain / sigma / sigma_v is not decided by noise.
# Stage 2: the v7 held-out pipeline (clustering + naming + positions) with the best setting
#          -> simulated held-out score and subs/sub_${TAG}.csv.
{ echo "export TAG=${TAG:-v8} YAW=${YAW:-../feats/yaw_learned12}"; cat << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
echo "[$TAG] yaw/speed files: $YAW"
mkdir -p ../feats/${TAG}grid

echo "===== STAGE 1: positioning grid (oracle circuit, lap-sim profiles) ====="
CONFIGS="1.0,3,0 1.05,3,0 1.0,3,0.05 1.0,3,0.1 1.0,3,0.2 1.05,3,0.1 1.0,6,0 1.0,6,0.1 1.0,6,0.2"
k=0
for C in $CONFIGS; do
  k=$((k+1))
  IFS=, read G S V <<< "$C"
  echo "[grid] $k/9  gain $G  sigma $S  sigma_v $V"
  python -u match.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --yaw_dir $YAW \
     --ids ../data/val_ids.txt --gain $G --sigma $S --sigma_v $V --force_sim all --oracle_track \
     --out ../feats/${TAG}grid/g${G}_s${S}_v${V}.csv --calib_out ../feats/${TAG}grid/calib_tmp.json --workers 22 \
     | grep -E "SCORE  plain" | head -1
done

python - << 'EOF'
import glob, json, os, pandas as pd
TAG = os.environ['TAG']
H = {"2025_hungarian", "2025_canadian", "2025_austrian"}
rows = []
for f in sorted(glob.glob(f"../feats/{TAG}grid/g*_scores.csv")):
    sc = pd.read_csv(f); tag = f.split("/")[-1][:-len("_scores.csv")]
    g, s, v = [float(x[1:]) for x in tag.split("_")]
    ho = sc[sc.track.isin(H)]
    rows.append(dict(gain=g, sigma=s, sigma_v=v, score_all=sc.score.mean(), score_ho3=ho.score.mean(),
                     start_med=sc.e_start_m.median(), start_mean=sc.e_start_m.mean(),
                     span_med=sc.e_span_m.median(), span_mean=sc.e_span_m.mean(),
                     s_start=sc.s_start.mean(), s_span=sc.s_span.mean(), s_path=sc.s_path.mean()))
t = pd.DataFrame(rows)
t["select"] = 0.5 * (t.score_all + t.score_ho3)
t = t.sort_values("select", ascending=False)
print(f"\n==== {TAG} positioning grid (true circuit given, lap-sim profiles) ====")
print(t.round(3).to_string(index=False))
b = t.iloc[0]
json.dump({"gain": float(b.gain), "sigma": float(b.sigma), "sigma_v": float(b.sigma_v)},
          open(f"../feats/{TAG}grid/best.json", "w"))
print(f"\n[{TAG}] best: gain {b.gain}  sigma {b.sigma}  sigma_v {b.sigma_v}")
EOF

G=$(python -c "import json; print(json.load(open('../feats/${TAG}grid/best.json'))['gain'])")
S=$(python -c "import json; print(json.load(open('../feats/${TAG}grid/best.json'))['sigma'])")
V=$(python -c "import json; print(json.load(open('../feats/${TAG}grid/best.json'))['sigma_v'])")
THR=$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['share'])")
ENDM=$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['end_mode'])")
MOPT="--yaw_dir $YAW --gain $G --sigma $S --sigma_v $V --workers 22"

echo "===== STAGE 2a: simulated held-out circuits (hungarian, canadian, austrian) ====="
python -u heldout.py --mode eval --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz" --ret_diag ../feats/ret_cpu3_val_diag.csv --share_thr $THR --unknown_ids_out ../feats/ho_${TAG}_val_unknown.txt
for T in 2025_hungarian 2025_canadian 2025_austrian; do
  python -u match.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl $MOPT --ids ../feats/ho_${TAG}_val_unknown.txt --restrict_tracks $T --out ../feats/ho_${TAG}val_$T.csv --calib_out ../feats/${TAG}grid/calib_tmp.json > /dev/null
done
python -u heldout.py --mode eval --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz" --ret_diag ../feats/ret_cpu3_val_diag.csv --share_thr $THR --tracks 2025_hungarian,2025_canadian,2025_austrian --preds ../feats/ho_${TAG}val_2025_hungarian.csv,../feats/ho_${TAG}val_2025_canadian.csv,../feats/ho_${TAG}val_2025_austrian.csv --priors ../feats/priors_val.pkl --out ../feats/ho_${TAG}val_cluster.csv | grep -A8 "held-out pipeline" || true
echo "(v7 on the same clips: 0.7063)"

echo "===== STAGE 2b: TEST (Netherlands, Miami, Sao Paulo) -> subs/sub_${TAG}.csv ====="
python -u heldout.py --mode test --data_dir ../data --emb "../feats/emb_cpu_validation_s*of3.npz" --ret_diag ../subs/sub_retrieval_cpu_v3_diag.csv --share_thr $THR --unknown_ids_out ../feats/ho_${TAG}_test_unknown.txt
for T in 2025_dutch 2025_miami 2025_são_paulo; do
  python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl $MOPT --ids ../feats/ho_${TAG}_test_unknown.txt --restrict_tracks $T --out ../feats/ho_${TAG}test_$T.csv | tail -1
done
python -u heldout.py --mode test --data_dir ../data --emb "../feats/emb_cpu_validation_s*of3.npz" --ret_diag ../subs/sub_retrieval_cpu_v3_diag.csv --share_thr $THR --tracks 2025_dutch,2025_miami,2025_são_paulo --preds ../feats/ho_${TAG}test_2025_dutch.csv,../feats/ho_${TAG}test_2025_miami.csv,../feats/ho_${TAG}test_2025_são_paulo.csv --out ../subs/sub_heldout_cluster_${TAG}.csv | grep -E "assignment|agrees|wrote" || true
python -u retrieve.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --bank "../feats/emb_cpu_train_s*of4.npz" --query "../feats/emb_cpu_validation_s*of3.npz" --unknown_rule share --unknown_thr $THR --end_mode $ENDM --fallback_csv ../subs/sub_heldout_cluster_${TAG}.csv --out ../subs/sub_${TAG}.csv | tail -4
echo "[$TAG] done"
EOP
} | /scratch/ln2614/f1/ctr.sh
