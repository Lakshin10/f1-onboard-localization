#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v60
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=07:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v60 (CPU): finer seen-alignment geometry (seen_align5.py = seen_align3 + geometry args + circuits in parallel).
#  v43 setting (w320 d100 p1 x2, span blend 0.5) on the grouped split with 4 geometries:
#    A  start grid 5 m,   bin 10 m, kappa 0.94-1.06 step 0.02   (current = reference)
#    B  start grid 2.5 m, bin 10 m, kappa 0.94-1.06 step 0.01
#    C  start grid 2.5 m, bin 5 m,  kappa 0.94-1.06 step 0.01
#    D  start grid 2.5 m, bin 10 m, kappa 0.90-1.10 step 0.01
#  Gate: best of B/C/D >= A + 0.001 -> test with that geometry -> seen rows replace final_v58 rows that are still the
#  v43 seen rows (exact-match / link rows from v55-v58 untouched) -> subs/final_v60.csv
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
declare -A GEO=( [A]="--grid 5 --bin 10 --kappas 0.94,1.06,0.02" [B]="--grid 2.5 --bin 10 --kappas 0.94,1.06,0.01" \
                 [C]="--grid 2.5 --bin 5 --kappas 0.94,1.06,0.01" [D]="--grid 2.5 --bin 10 --kappas 0.90,1.10,0.01" )
for G in A B C D; do
  echo "===== eval geometry $G: ${GEO[$G]} ($(date +%H:%M)) ====="
  python -u seen_align5.py --mode eval ${GEO[$G]} --priors ../feats/priors_val.pkl --bank ../feats/emb_ft_train.npz \
    --ids ../data/val_grp_ids.txt --exclude_tracks $H --yaw_dir ../feats/yaw_aens --base ../feats/ret_grpS_ft_val.csv \
    --w_apps 320 --deltas 100 --p2s 1.0 --extras 2 --blend_ws 0.5 --ref w320_d100_p1_x2_hyb_b0.5 --workers 22 \
    --out ../feats/s60${G}_val.csv < /dev/null | grep --line-buffered -E "geometry|usable|done|best|  [0-9]{4}_"
done
echo "===== gate ====="
PICK=$(python - << 'EOF'
import json
s = {g: json.load(open(f"../feats/s60{g}_val_best.json")) for g in "ABCD"}
for g, b in s.items():
    print(f"[v60] {g}: {b['score']:.4f} ({b['variant']}, {b['score'] - s['A']['score']:+.4f} vs A)", flush=True)
best = max("BCD", key=lambda g: s[g]["score"])
gain = s[best]["score"] - s["A"]["score"]
print(f"PICK {best if gain >= 0.001 else 'none'}")
EOF
)
echo "$PICK" | grep -v PICK
P=$(echo "$PICK" | grep PICK | awk '{print $2}')
if [ "$P" == "none" ]; then echo "[v60] no geometry beats A by >= 0.001 -> final_v60 not written"; echo "[v60] done"; exit 0; fi
echo "===== test with geometry $P: ${GEO[$P]} ($(date +%H:%M)) ====="
python -u seen_align5.py --mode test ${GEO[$P]} --priors ../feats/priors_full.pkl --bank ../feats/emb_ftall_train.npz \
  --query ../feats/emb_ftall_validation.npz --yaw_dir ../feats/yaw_fused2 --base ../subs/sub_v39.csv \
  --skip_ids ../subs/sub_heldout_align_v39.csv --config ../feats/s60${P}_val_best.json --workers 22 \
  --out ../subs/sub_seen_align_v60.csv < /dev/null | grep --line-buffered -E "geometry|usable|done|test"
python - << 'EOF'
import numpy as np, pandas as pd
cols = ["fraction_start", "fraction_end"]
f = pd.read_csv("../subs/final_v58.csv", encoding="utf-8").set_index("clip_id")
o = pd.read_csv("../subs/sub_seen_align_v43.csv", encoding="utf-8").set_index("clip_id")
n = pd.read_csv("../subs/sub_seen_align_v60.csv", encoding="utf-8").set_index("clip_id")
ids = o.index.intersection(n.index).intersection(f.index)
same = ids[(np.abs(f.loc[ids, cols].to_numpy() - o.loc[ids, cols].to_numpy()).max(1) < 1e-7) & (f.loc[ids, "track"] == o.loc[ids, "track"]).to_numpy()]
f.loc[same, n.columns.drop("track")] = n.loc[same, n.columns.drop("track")].values
d = np.abs(n.loc[same, "fraction_start"] - o.loc[same, "fraction_start"])
print(f"[v60] {len(ids)} seen rows, {len(same)} still v43 rows -> replaced; start moved > 0.001 lap: {(d > 0.001).sum()}, "
      f"> 0.005 lap: {(d > 0.005).sum()}")
f.reset_index().to_csv("../subs/final_v60.csv", index=False, encoding="utf-8")
print(f"[v60] final_v60.csv: {len(f)} rows")
EOF
echo "[v60] done"
EOP
