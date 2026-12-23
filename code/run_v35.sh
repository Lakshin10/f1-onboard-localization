#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v35
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v35 (CPU): tune the v32 seen-circuit start (svoteP = 0.5 * speed-alignment start + 0.5 * joint start).
#   grid: speed-alignment inlier width 8 / 15 / 25 m  x  weight of the speed start 0.3 / 0.5 / 0.7 / 1.0
#   grouped split, scored after the span blend 0.75; test only if the best beats svoteP by >= 0.001
#   test rows -> same rerouting as v33b (cluster 0 + ft share >= 0.95 & unseen fit > 12 deg) -> sub_v35
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
echo "===== 1. grouped-split eval ====="
python -u retrieve.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --bank ../feats/emb_ft_train.npz --ids ../data/val_grp_ids.txt --exclude_bank_tracks $H --end_mode joint --speed_dir ../feats/yaw_aens --speed_sigmas 0.12 --svote_inls 8,15,25 --svote_ws 0.3,0.5,0.7,1.0 --blend_w 0.75 --out ../feats/ret_grpQ_ft_val.csv < /dev/null | grep -E "learned speed" || true
python - << 'EOF'
import json
s = json.load(open("../feats/ret_grpQ_ft_val_thr.json"))["mode_scores"]
for k, v in sorted(s.items(), key=lambda x: -x[1])[:14]:
    print(f"  {k:11s} {v:.4f}  {v - s['svoteP']:+.4f} vs svoteP (v32)")
b = max(s, key=s.get)
json.dump({"mode": b if s[b] - s["svoteP"] >= 0.001 else "svoteP"}, open("../feats/v35_best.json", "w"))
EOF
B=$(python -c "import json; print(json.load(open('../feats/v35_best.json'))['mode'])")
echo "[v35] chosen mode: $B"
if [ "$B" = "svoteP" ]; then echo "[v35] nothing beats svoteP by 0.001 -> keep v33b"; echo "[v35] done"; exit 0; fi
echo "===== 2. test -> sub_v35 ====="
python -u retrieve.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --bank ../feats/emb_ftall_train.npz --query ../feats/emb_ftall_validation.npz --unknown_rule share --unknown_thr 0 --end_mode $B --speed_dir ../feats/yaw_fused2 --svote_inls 8,15,25 --svote_ws 0.3,0.5,0.7,1.0 --out ../subs/ret_ftallQ_test.csv < /dev/null | grep -E "learned speed" || true
python reroute.py --tag v35 --clusters 0 --clip_share 0.95 --clip_rmse 12 --seen_csv ../subs/ret_ftallQ_test.csv
python -u speed_span.py --mode test --priors ../feats/priors_full.pkl --pred ../subs/tmp_v35.csv --yaw_dir ../feats/yaw_fused2 --seen_cfg ../feats/ss_w0.75.json --heldout_cfg ../feats/ss_off.json --heldout_csv ../subs/sub_heldout_bank_v35.csv --out ../subs/sub_v35.csv < /dev/null | tail -1
python - << 'EOF'
import pandas as pd
a = pd.read_csv("../subs/sub_v33b.csv").set_index("clip_id"); b = pd.read_csv("../subs/sub_v35.csv").set_index("clip_id").reindex(a.index)
print(f"[v35] vs v33b: track changed {(a.track != b.track).sum()}, start moved > 0.005 lap {(abs(a.fraction_start - b.fraction_start) > 0.005).sum()}")
EOF
echo "[v35] done"
EOP
