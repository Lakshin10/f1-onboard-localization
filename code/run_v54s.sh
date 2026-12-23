#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v54s
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v54s (A100): yaw self-training ROUND 2 - pseudo labels from the v53 rows (round-1 yaw + fusion), filter vs the round-1 yaw.
/scratch/ln2614/f1/ctr_gpu.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
python - << 'EOF'
import pickle, pandas as pd
from fuse_pick import fuse_n
from f1common import nfc
pri = pickle.load(open("../feats/priors_val.pkl", "rb")); L = {nfc(t): r["geom"].L for t, r in pri["tracks"].items()}
f, frac = fuse_n([pd.read_csv("../feats/fsZstn_h2_v0.5.csv"), pd.read_csv("../feats/fsV_v0.5_h3.csv")], L, 50.0, "mean")
f.to_csv("../feats/fsV53_sim.csv", index=False, encoding="utf-8"); print(f"[v54s] v53 simulation rows (stn+cur mean, fused {frac*100:.1f}%) -> ../feats/fsV53_sim.csv")
EOF
python -u yaw_selftrain.py --mode sim --priors ../feats/priors_val.pkl --pseudo_rows ../feats/fsV53_sim.csv --speed_dir ../feats/yaw_mix3_h --cur_yaw ../feats/yaw_stnm_h --holdout_tracks 2025_hungarian,2025_canadian,2025_austrian --out_dir ../feats/yaw_st2_h --seeds 0,1,2 --epochs 25 --threads 12 < /dev/null
echo "[v54s] done"
EOP
