#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v61
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v61 (CPU): SEEN row ensemble. Several seen alignments that differ in speed/yaw model, appearance weight, speed-shape
#  weight and geometry; rows fused per clip with fuse_pick.py (sets within 50 m of the medoid start -> mean / medoid).
#  Members (val yaw -> test yaw):
#    A   current v43 setting (geometry A, w_app 320, w_v 1)  yaw_aens -> yaw_fused2   (val rows from v60, test = sub_seen_align_v43)
#    D   geometry D (kappa 0.90-1.10 / 0.01, start 2.5 m)    yaw_aens -> yaw_fused2   (val rows from v60)
#    T   team-aware audio speed model                          yaw_tm_aens -> yaw_tm_aens
#    TV  T with w_v 0.5
#    V   w_v 0.5                                               yaw_aens -> yaw_fused2
#    W1  w_app 160                                             yaw_aens -> yaw_fused2
#    W6  w_app 640                                             yaw_aens -> yaw_fused2
#  Gate: best combo >= A + 0.001 (seen-weighted grouped score), no listed circuit drops > 0.01 -> test runs for the
#  picked members -> fused seen rows replace final_v58 rows that are still v43 seen rows -> subs/final_v61.csv
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
GA="--grid 5 --bin 10 --kappas 0.94,1.06,0.02"
GD="--grid 2.5 --bin 10 --kappas 0.90,1.10,0.01"
declare -A GEO=( [A]="$GA" [D]="$GD" [T]="$GA" [TV]="$GA" [V]="$GA" [W1]="$GA" [W6]="$GA" )
declare -A WAPP=( [A]=320 [D]=320 [T]=320 [TV]=320 [V]=320 [W1]=160 [W6]=640 )
declare -A WV=( [A]=1.0 [D]=1.0 [T]=1.0 [TV]=0.5 [V]=0.5 [W1]=1.0 [W6]=1.0 )
declare -A YV=( [A]=yaw_aens [D]=yaw_aens [T]=yaw_tm_aens [TV]=yaw_tm_aens [V]=yaw_aens [W1]=yaw_aens [W6]=yaw_aens )
declare -A YT=( [A]=yaw_fused2 [D]=yaw_fused2 [T]=yaw_tm_aens [TV]=yaw_tm_aens [V]=yaw_fused2 [W1]=yaw_fused2 [W6]=yaw_fused2 )
cp ../feats/s60A_val.csv ../feats/s61A_val.csv; cp ../feats/s60A_val_best.json ../feats/s61A_val_best.json
cp ../feats/s60D_val.csv ../feats/s61D_val.csv; cp ../feats/s60D_val_best.json ../feats/s61D_val_best.json
cp ../subs/sub_seen_align_v43.csv ../subs/sub_seen_v61A.csv
for M in T TV V W1 W6; do
  echo "===== eval member $M ($(date +%H:%M)) ====="
  python -u seen_align5.py --mode eval ${GEO[$M]} --w_v ${WV[$M]} --priors ../feats/priors_val.pkl --bank ../feats/emb_ft_train.npz \
    --ids ../data/val_grp_ids.txt --exclude_tracks $H --yaw_dir ../feats/${YV[$M]} --base ../feats/ret_grpS_ft_val.csv \
    --w_apps ${WAPP[$M]} --deltas 100 --p2s 1.0 --extras 2 --blend_ws 0.5 --ref none --workers 22 \
    --out ../feats/s61${M}_val.csv < /dev/null | grep --line-buffered -E "usable|cfg|best"
done
echo "===== fusion eval ($(date +%H:%M)) ====="
SETS=""; for M in A D T TV V W1 W6; do SETS="$SETS,$M=../feats/s61${M}_val.csv:../subs/sub_seen_v61${M}.csv"; done
python -u fuse_pick.py --mode eval --sets ${SETS:1} --priors ../feats/priors_val.pkl --weights ../feats/w_seen.csv \
  --tracks 2025_monaco,2025_belgian,2025_spanish,2025_italian,2025_mexico_city,2025_las_vegas,2025_qatar,2025_chinese,2025_australian,2025_azerbaijan \
  --combos "A+D,A+T,A+TV,A+V,A+D+T,A+T+V,A+D+T+V,A+T+TV,A+D+T+TV+V,A+W1+W6,A+T+W1+W6,A+D+T+TV+V+W1+W6" \
  --ref_rows A --gain 0.001 --max_drop 0.01 --pick ../feats/v61_pick.json < /dev/null
GO=$(python -c "import json; print(1 if json.load(open('../feats/v61_pick.json'))['go'] else 0)")
if [ "$GO" != "1" ]; then echo "[v61] no combo passed -> final_v61 not written"; echo "[v61] done"; exit 0; fi
for M in $(python -c "import json; print(' '.join(json.load(open('../feats/v61_pick.json'))['names']))"); do
  [ "$M" == "A" ] && continue
  echo "===== test member $M ($(date +%H:%M)) ====="
  python -u seen_align5.py --mode test ${GEO[$M]} --w_v ${WV[$M]} --priors ../feats/priors_full.pkl --bank ../feats/emb_ftall_train.npz \
    --query ../feats/emb_ftall_validation.npz --yaw_dir ../feats/${YT[$M]} --base ../subs/sub_v39.csv \
    --skip_ids ../subs/sub_heldout_align_v39.csv --config ../feats/s61${M}_val_best.json --workers 22 \
    --out ../subs/sub_seen_v61${M}.csv < /dev/null | grep --line-buffered -E "usable|cfg|test"
done
python -u fuse_pick.py --mode test --priors ../feats/priors_full.pkl --pick ../feats/v61_pick.json --out ../subs/sub_seen_v61.csv < /dev/null
python - << 'EOF'
import numpy as np, pandas as pd
cols = ["fraction_start", "fraction_end"]
f = pd.read_csv("../subs/final_v58.csv", encoding="utf-8").set_index("clip_id")
o = pd.read_csv("../subs/sub_seen_align_v43.csv", encoding="utf-8").set_index("clip_id")
n = pd.read_csv("../subs/sub_seen_v61.csv", encoding="utf-8").set_index("clip_id")
ids = o.index.intersection(n.index).intersection(f.index)
same = ids[(np.abs(f.loc[ids, cols].to_numpy() - o.loc[ids, cols].to_numpy()).max(1) < 1e-7) & (f.loc[ids, "track"] == o.loc[ids, "track"]).to_numpy()]
num = [c for c in n.columns if c != "track"]
f.loc[same, num] = n.loc[same, num].values
d = np.abs(n.loc[same, "fraction_start"] - o.loc[same, "fraction_start"])
print(f"[v61] {len(ids)} seen rows, {len(same)} still v43 rows -> replaced; start moved > 0.001 lap: {(d > 0.001).sum()}, "
      f"> 0.005 lap: {(d > 0.005).sum()}")
f.reset_index().to_csv("../subs/final_v61.csv", index=False, encoding="utf-8")
print(f"[v61] final_v61.csv: {len(f)} rows")
EOF
echo "[v61] done"
EOP
