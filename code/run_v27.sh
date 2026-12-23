#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v27
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Why did the audio speed not help the seen span on test? Label-free check + recombined files.
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
python -u speed_agree.py < /dev/null
python - << 'EOF'
import glob, os, numpy as np
os.makedirs("../feats/yaw_fused", exist_ok=True); n = 0
for f in glob.glob("../feats/yaw_ens/*.npz"):
    c = os.path.basename(f); g = "../feats/yaw_seq_a/" + c
    z = dict(np.load(f))
    if os.path.exists(g):
        s = np.load(g)["speed"]; k = min(len(s), len(z["speed"]))
        z["speed"] = np.concatenate([np.sqrt(np.maximum(s[:k], 1) * np.maximum(z["speed"][:k], 1)), z["speed"][k:]]); n += 1
    np.savez_compressed("../feats/yaw_fused/" + c, **z)
print(f"[v27] fused speed (geometric mean ens x audio) for {n} clips")
import pandas as pd
best = pd.read_csv("../subs/sub_v22_w0.5.csv", encoding="utf-8").set_index("clip_id")
v26 = pd.read_csv("../subs/sub_v26.csv", encoding="utf-8").set_index("clip_id")
ho = list(pd.read_csv("../subs/sub_heldout_bank_v26.csv").clip_id)
out = best.copy(); out.loc[ho] = v26.loc[ho, out.columns].values
out.reset_index().to_csv("../subs/sub_v27a.csv", index=False, encoding="utf-8")
print(f"[v27a] seen rows from v22_w0.5 (flow-ensemble span), {len(ho)} held-out rows from v26 (audio speed)")
EOF
echo '{"w": 0.5, "path": "profile"}' > ../feats/ss_w0.5.json
python -u speed_span.py --mode test --priors ../feats/priors_full.pkl --pred ../subs/tmp_v26.csv --yaw_dir ../feats/yaw_fused --seen_cfg ../feats/ss_w0.5.json --heldout_cfg ../feats/ss_off.json --heldout_csv ../subs/sub_heldout_bank_v26.csv --out ../subs/sub_v27b.csv < /dev/null | tail -1
echo "[v27] done  (v27a = flow-ensemble seen span + audio held-out; v27b = fused speed seen span w0.5 + audio held-out)"
EOP
