#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v32
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v32 (CPU): learned speed inside the SEEN-circuit start fit (aimed at clips starting on straights).
#   jointP<sigma> = joint fit whose Hough votes are weighted by how well the implied distance matches the learned distance
#   svote         = start from aligning the learned cumulative distance to the matched frames (s_j = s0 + c*cum(t_k))
#   svoteP        = average of the svote and joint starts
#   eval: grouped split (fine-tuned grouped model, audio-ensemble speed = held-out predictions), each mode scored
#         after the span blend w=0.75 used in the submission. Test only if the best mode beats joint by >= 0.001.
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
echo "===== 1. grouped-split eval: seen circuits, all start modes ====="
python -u retrieve.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --bank ../feats/emb_ft_train.npz --ids ../data/val_grp_ids.txt --exclude_bank_tracks $H --end_mode joint --speed_dir ../feats/yaw_aens --speed_sigmas 0.03,0.05,0.08,0.12 --blend_w 0.75 --out ../feats/ret_grpP_ft_val.csv < /dev/null | grep -E "learned speed|end_mode=|span blend|best end_mode"
B=$(python -c "import json; m=json.load(open('../feats/ret_grpP_ft_val_thr.json')); s=m['mode_scores']; b=max(s, key=s.get); print(b if s[b] - s['joint'] >= 0.001 else 'joint')")
python -c "import json; s=json.load(open('../feats/ret_grpP_ft_val_thr.json'))['mode_scores']; [print(f'  {k:11s} {v:.4f}  {v - s[\"joint\"]:+.4f} vs joint') for k, v in sorted(s.items(), key=lambda x: -x[1])]"
echo "[v32] chosen mode: $B"
if [ "$B" = "joint" ]; then echo "[v32] no mode beats joint by 0.001 -> no new submission"; echo "[v32] done"; exit 0; fi

echo "===== 2. test: seen rows with mode $B -> sub_v32 ====="
python -u retrieve.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --bank ../feats/emb_ftall_train.npz --query ../feats/emb_ftall_validation.npz --unknown_rule share --unknown_thr 0 --end_mode $B --speed_dir ../feats/yaw_fused2 --out ../subs/ret_ftallP_test.csv < /dev/null | grep -E "learned speed" || true
python - << 'EOF'
import pandas as pd
seen = pd.read_csv("../subs/ret_ftallP_test.csv", encoding="utf-8").set_index("clip_id")
old = pd.read_csv("../subs/ret_ftall_test.csv", encoding="utf-8").set_index("clip_id").reindex(seen.index)
ho = pd.read_csv("../subs/sub_heldout_bank_v29.csv", encoding="utf-8").set_index("clip_id")
d = (seen.fraction_start - old.fraction_start).abs(); s_ = ~seen.index.isin(ho.index)
print(f"[v32] seen test clips: start moved > 0.005 lap for {(d[s_] > 0.005).sum()} of {s_.sum()}, > 0.02 lap for {(d[s_] > 0.02).sum()}")
out = seen.copy(); out.loc[ho.index, ho.columns] = ho.values
out.reset_index().to_csv("../subs/tmp_v32.csv", index=False, encoding="utf-8")
EOF
python -u speed_span.py --mode test --priors ../feats/priors_full.pkl --pred ../subs/tmp_v32.csv --yaw_dir ../feats/yaw_fused2 --seen_cfg ../feats/ss_w0.75.json --heldout_cfg ../feats/ss_off.json --heldout_csv ../subs/sub_heldout_bank_v29.csv --out ../subs/sub_v32.csv < /dev/null | tail -1
echo "[v32] done"
EOP
