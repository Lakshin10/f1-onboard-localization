#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v59c
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v59c (CPU, after v59g): ensemble of the team-aware audio models -> feats/yaw_tm_aens; span rescaling
#  span * (1 - w + w * D_new / D_old) validated on the grouped split (seen) and the simulation (unseen);
#  best w per branch if it gains >= +0.0005 -> applied to final_v58 (exact rows from v55/v56 untouched) -> subs/final_v59.csv
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
python -u ens_yaw.py --dirs ../feats/yaw_tm_a1,../feats/yaw_tm_a2,../feats/yaw_tm_a3 --out_dir ../feats/yaw_tm_aens --min_models 1 | tail -1
python -u span_rescale.py --mode eval --old ../feats/yaw_aens --new ../feats/yaw_tm_aens < /dev/null
W=$(python -c "
import pandas as pd
r = pd.read_csv('../feats/span_rescale.csv'); out = []
for b in ('seen', 'unseen'):
    x = r[r.branch == b].sort_values('gain').iloc[-1]; out.append(str(x.w if x.gain >= 0.0005 else 0))
print(' '.join(out))")
set -- $W
echo "[v59] w seen $1, w unseen $2"
if [ "$1" = "0" ] && [ "$2" = "0" ]; then echo "[v59] no gain -> final_v59 not written"; echo "[v59] done"; exit 0; fi
python -u span_rescale.py --mode test --rows ../subs/final_v58.csv --skip_from ../subs/final_v43_v53.csv:../subs/final_v56b.csv --old ../feats/yaw_aens --new ../feats/yaw_tm_aens --w_seen $1 --w_unseen $2 --out ../subs/final_v59.csv < /dev/null
echo "[v59] done"
EOP
