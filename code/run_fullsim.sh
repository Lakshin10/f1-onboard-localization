#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_fullsim
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Full-circuit held-out simulation: ALL training clips of hungarian/canadian/austrian (+ the
# validation clips of the other circuits, so false "unknowns" are included) go through the
# real held-out pipeline (unknown detection -> clustering -> naming -> positions). This is
# the realistic-density testbed for the transductive ideas.
# Env: TAG (fs7)  YAW (../feats/yaw_learned12h)  G (1.0516) S (3) V (0) M (0 = mbr off)
#   default = the v7 settings;  e.g. sbatch --export=ALL,TAG=fs8,V=0.1 run_fullsim.sh
{ echo "export TAG=${TAG:-fs7} YAW=${YAW:-../feats/yaw_learned12h} G=${G:-1.0516} S=${S:-3} V=${V:-0} M=${M:-0} PRI=${PRI:-../feats/priors_val.pkl}"; cat << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
echo "[$TAG] yaw $YAW  gain $G  sigma $S  sigma_v $V  mbr_tau $M"
if [ ! -f ../feats/ret_fs_val_diag.csv ]; then
python - << 'EOF'
import pandas as pd, unicodedata
nfc = lambda x: unicodedata.normalize("NFC", x)
tr = pd.read_csv("../data/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc)
H = {"2025_hungarian", "2025_canadian", "2025_austrian"}
val = [l.strip() for l in open("../data/val_ids.txt") if l.strip()]
ids = sorted(set(val) | set(tr[tr.track.isin(H)].clip_id))
open("../feats/fs_ids.txt", "w").write("\n".join(ids) + "\n")
print(f"[fs] {len(ids)} clips: {tr[tr.track.isin(H)].track.value_counts().to_dict()} held-out + {len(val)} validation")
EOF
python -u retrieve.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --bank "../feats/emb_cpu_train_s*of4.npz" --ids ../feats/fs_ids.txt --exclude_bank_tracks $H --out ../feats/ret_fs_val.csv | grep -E "bank:|best unknown|SCORE  plain" || true
fi
THR=$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['share'])")
MOPT="--yaw_dir $YAW --gain $G --sigma $S --sigma_v $V --mbr_tau $M --workers 22"
python -u heldout.py --mode eval --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz" --ret_diag ../feats/ret_fs_val_diag.csv --share_thr $THR --unknown_ids_out ../feats/${TAG}_unknown.txt
for T in 2025_hungarian 2025_canadian 2025_austrian; do
  python -u match.py --mode eval --data_dir ../data --priors $PRI $MOPT --ids ../feats/${TAG}_unknown.txt --restrict_tracks $T --out ../feats/${TAG}_$T.csv --calib_out ../feats/${TAG}_calib_tmp.json > /dev/null
done
python -u heldout.py --mode eval --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz" --ret_diag ../feats/ret_fs_val_diag.csv --share_thr $THR --tracks $H --preds ../feats/${TAG}_2025_hungarian.csv,../feats/${TAG}_2025_canadian.csv,../feats/${TAG}_2025_austrian.csv --priors ../feats/priors_val.pkl --out ../feats/${TAG}_cluster.csv | grep -E "unknown clips|cluster sizes|assignment|agrees|track accuracy|start error|span  error|SCORE" || true
echo "----- positioning given the right circuit (where the held-out score is lost) -----"
python -u diag_tail.py --label "$TAG positions" --ok_only --scores "../feats/${TAG}_2025_*_scores.csv" --diag "../feats/${TAG}_2025_*_diag.csv"
echo "----- whole held-out pipeline -----"
python -u diag_tail.py --label "$TAG pipeline" --scores ../feats/${TAG}_cluster_scores.csv | head -12
echo "[$TAG] done"
EOP
} | /scratch/ln2614/f1/ctr.sh
