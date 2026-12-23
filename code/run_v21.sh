#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v21
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
THR=$(python -c "import json; print(json.load(open('../feats/ret_grp_head_val_thr.json'))['share'])")
python -u retrieve.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --bank ../feats/emb_head_train.npz --query ../feats/emb_head_validation.npz --unknown_rule share --unknown_thr $THR --end_mode joint --out ../subs/ret_head_test.csv | tail -2
python - << 'EOF'
import pandas as pd
new = pd.read_csv("../subs/ret_head_test.csv", encoding="utf-8").set_index("clip_id")
old = pd.read_csv("../subs/tmp_v19.csv", encoding="utf-8").set_index("clip_id")
ho = set(pd.read_csv("../subs/sub_heldout_bank_v19.csv").clip_id)
seen = [c for c in old.index if c not in ho]
out = old.copy(); out.loc[seen] = new.loc[seen, out.columns].values
print(f"[v21] seen rows changed track: {(old.loc[seen, 'track'] != out.loc[seen, 'track']).sum()}, start moved >100 m: "
      f"{((old.loc[seen, 'fraction_start'] - out.loc[seen, 'fraction_start']).abs() > 0.02).sum()} of {len(seen)}")
out.reset_index().to_csv("../subs/tmp_v21.csv", index=False, encoding="utf-8")
EOF
python -u speed_span.py --mode test --priors ../feats/priors_full.pkl --pred ../subs/tmp_v21.csv --yaw_dir ../feats/yaw_ens --seen_cfg ../feats/ss_w0.75.json --heldout_cfg ../feats/ss_off.json --heldout_csv ../subs/sub_heldout_bank_v19.csv --out ../subs/sub_v21.csv | tail -1
echo "[v21] done"
EOP
