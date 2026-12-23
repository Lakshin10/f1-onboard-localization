#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v18
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v18: tune the seen-circuit choices on validation RE-WEIGHTED to look like test (shift_check.py)
#  1. importance weights (w_seen.csv, w_ho.csv)
#  2. speed-span weight re-tuned with the weights            -> sub_v18a = v16b with that weight
#  3. map-matcher fallback where retrieval is weak (seen_fuse) -> sub_v18  = v18a + fallback
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
echo "===== 1. importance weights ====="
python -u shift_check.py --feats ../feats --subs ../subs 2>/dev/null | grep -E "AUC|\[seen\]|\[held-out\]"
echo "===== 2. speed-span weight, test-weighted ====="
python -u speed_span.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --pred ../feats/ret_joint_val.csv --yaw_dir ../feats/yaw_ens --weights ../feats/w_seen.csv --out ../feats/ss_seen_w.csv --label "seen, weighted"
echo '{"w": 0.0, "path": "profile"}' > ../feats/ss_off.json
python -u speed_span.py --mode test --priors ../feats/priors_val.pkl --pred ../feats/ret_joint_val.csv --yaw_dir ../feats/yaw_ens --seen_cfg ../feats/ss_seen_w_best.json --out ../feats/ret_joint_ss_val.csv | tail -1
python -u speed_span.py --mode test --priors ../feats/priors_full.pkl --pred ../subs/tmp_v16b.csv --yaw_dir ../feats/yaw_ens --seen_cfg ../feats/ss_seen_w_best.json --heldout_cfg ../feats/ss_off.json --heldout_csv ../subs/sub_heldout_bank_v16b.csv --out ../subs/sub_v18a.csv | tail -1
echo "===== 3. map-matcher fallback on seen circuits ====="
python -u match.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --yaw_dir ../feats/yaw_ens --ids ../data/val_ids.txt --track_csv ../feats/ret_joint_val.csv --gain 1.0 --sigma 3 --sigma_v 0.05 --mbr_tau 1 --workers 22 --out ../feats/sm_val.csv --calib_out ../feats/sm_calib_tmp.json | grep -E "SCORE  plain|start error|span  error" | head -3
python -u seen_fuse.py --mode eval --ret ../feats/ret_joint_ss_val.csv --ret_diag ../feats/ret_joint_val_diag.csv --match ../feats/sm_val.csv --weights ../feats/w_seen.csv --data_dir ../data --priors ../feats/priors_val.pkl --out ../feats/fuse_val.csv
python - << 'EOF'
import pandas as pd
s = pd.read_csv("../subs/sub_v18a.csv", encoding="utf-8")
ho = set(pd.read_csv("../subs/sub_heldout_bank_v16b.csv").clip_id)
s[~s.clip_id.isin(ho)][["clip_id", "track"]].to_csv("../feats/seen_test_tracks.csv", index=False, encoding="utf-8")
print(f"[v18] {int((~s.clip_id.isin(ho)).sum())} seen test clips for the matcher")
EOF
python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --yaw_dir ../feats/yaw_ens --track_csv ../feats/seen_test_tracks.csv --gain 1.0 --sigma 3 --sigma_v 0.05 --mbr_tau 1 --workers 22 --out ../feats/sm_test.csv | tail -1
python -u seen_fuse.py --mode test --ret ../subs/sub_v18a.csv --ret_diag ../subs/sub_v10s_diag.csv --match ../feats/sm_test.csv --config ../feats/fuse_val_best.json --priors ../feats/priors_full.pkl --out ../subs/sub_v18.csv
echo "[v18] done"
EOP
