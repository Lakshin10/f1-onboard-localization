#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_ftall
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Final descriptor for test: same fine-tune as f1_ft but trained on ALL circuits and all sessions
# (the grouped split showed the recipe works; now give it every session, incl. Hungary/Canada/
# Austria, which are seen circuits in the test set). Only the random validation clips are held
# out, as a sanity check. 6000 steps (recall was still rising at 4000).
# -> sub_v22 = these seen rows + v19 held-out rows + speed-span 0.75 (and a 0.5 variant)
/scratch/ln2614/f1/ctr_gpu.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
python -u finetune_dino.py --data_dir ../data --priors ../feats/priors_full.pkl --val_ids ../data/val_ids.txt --exclude_tracks "" --arch dinov2_vitb14 --unfreeze 4 --steps 6000 --P 64 --K 4 --eval_every 2000 --workers 10 --tag ftall
python -u retrieve.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --bank ../feats/emb_ftall_train.npz --query ../feats/emb_ftall_validation.npz --unknown_rule share --unknown_thr 0 --end_mode joint --out ../subs/ret_ftall_test.csv | tail -2
python - << 'EOF'
import pandas as pd
new = pd.read_csv("../subs/ret_ftall_test.csv", encoding="utf-8").set_index("clip_id")
old = pd.read_csv("../subs/tmp_v19.csv", encoding="utf-8").set_index("clip_id")
ft = pd.read_csv("../subs/tmp_v20.csv", encoding="utf-8").set_index("clip_id")
ho = set(pd.read_csv("../subs/sub_heldout_bank_v19.csv").clip_id)
seen = [c for c in old.index if c not in ho]
out = old.copy(); out.loc[seen] = new.loc[seen, out.columns].values
d = (out.loc[seen, "fraction_start"] - ft.loc[seen, "fraction_start"]).abs()
print(f"[v22] vs v20 (grouped-split model): track changed {(out.loc[seen,'track'] != ft.loc[seen,'track']).sum()}, "
      f"start moved > 0.02 lap {(d > 0.02).sum()} of {len(seen)}")
out.reset_index().to_csv("../subs/tmp_v22.csv", index=False, encoding="utf-8")
EOF
echo '{"w": 0.5, "path": "profile"}' > ../feats/ss_w0.5.json
for W in 0.75 0.5; do
  python -u speed_span.py --mode test --priors ../feats/priors_full.pkl --pred ../subs/tmp_v22.csv --yaw_dir ../feats/yaw_ens --seen_cfg ../feats/ss_w$W.json --heldout_cfg ../feats/ss_off.json --heldout_csv ../subs/sub_heldout_bank_v19.csv --out ../subs/sub_v22_w$W.csv | tail -1
done
echo "[ftall] done"
EOP
