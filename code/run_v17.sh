#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v17
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Transductive held-out steps (allowed by the TA), all on top of the ensemble (v15/v16):
#  A. diagnostics: learned-speed accuracy on held-out circuits, loss breakdown of fs14
#  B. rebuilt speed profiles per held-out circuit (calib_profile.py) -> full-circuit sim fs17
#  C. reference bank (heldout_bank.py) on fs14 and fs17
#  D. test files:
#     sub_v16b = v16 + bank                       (no profile rebuild)
#     sub_v17  = v16 with rebuilt profiles        (no bank)
#     sub_v17b = v16 with rebuilt profiles + bank
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
TT=2025_dutch,2025_miami,2025_são_paulo
MOPT="--gain 1.0 --sigma 3 --sigma_v 0.05 --mbr_tau 0 --workers 22"
THR=$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['share'])")
JTHR=$(python -c "import json; print(json.load(open('../feats/ret_joint_val_thr.json'))['share'])")

echo "===== A. diagnostics ====="
python - << 'EOF'
import numpy as np, pandas as pd, os, unicodedata
nfc = lambda x: unicodedata.normalize("NFC", x)
tr = pd.read_csv("../data/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc)
H = {"2025_hungarian", "2025_canadian", "2025_austrian"}
ids = tr[tr.track.isin(H)].clip_id.tolist()
tel = pd.read_csv("../data/train_telemetry.csv", usecols=["clip_id", "t_s", "speed_mps"])
tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
r = []
for c in ids:
    f = f"../feats/yaw_ens_h/{c}.npz"
    if not os.path.exists(f) or c not in tel.groups: continue
    z = np.load(f); t = z["t"][: len(z["speed"]) + 1]; g = tel.get_group(c)
    v = np.interp(0.5 * (t[1:] + t[:-1]), g.t_s, g.speed_mps)
    D = (v * np.diff(t)).sum(); Dp = (z["speed"] * np.diff(t)).sum()
    r.append(dict(track=tr.set_index("clip_id").track[c], rel=(Dp - D) / max(D, 1), abs_m=abs(Dp - D)))
r = pd.DataFrame(r)
print("[diag] learned distance on held-out circuits (ensemble): signed bias / |error| per circuit")
print(r.groupby("track").agg(n=("rel", "size"), bias=("rel", "median"), rel_err=("rel", lambda x: x.abs().median()),
                             abs_err_m=("abs_m", "median")).round(3).to_string())
EOF
python -u diag_tail.py --label "fs14 positions" --ok_only --scores "../feats/fs14_2025_*_scores.csv" --diag "../feats/fs14_2025_*_diag.csv" | head -40

echo "===== B. rebuilt speed profiles: full-circuit simulation ====="
python -u calib_profile.py --priors ../feats/priors_val.pkl --priors_out ../feats/priors_val_cal.pkl --cluster_csv ../feats/fs14_cluster.csv --tracks $H --preds ../feats/fs14_2025_hungarian.csv,../feats/fs14_2025_canadian.csv,../feats/fs14_2025_austrian.csv --yaw_dir ../feats/yaw_ens_h --truth_data_dir ../data
for T in 2025_hungarian 2025_canadian 2025_austrian; do
  python -u match.py --mode eval --data_dir ../data --priors ../feats/priors_val_cal.pkl --yaw_dir ../feats/yaw_ens_h $MOPT --ids ../feats/fs14_unknown.txt --restrict_tracks $T --out ../feats/fs17_$T.csv --calib_out ../feats/fs17_calib_tmp.json > /dev/null
done
python -u heldout.py --mode eval --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz" --ret_diag ../feats/ret_fs_val_diag.csv --share_thr $THR --tracks $H --preds ../feats/fs17_2025_hungarian.csv,../feats/fs17_2025_canadian.csv,../feats/fs17_2025_austrian.csv --priors ../feats/priors_val.pkl --out ../feats/fs17_cluster.csv | grep -E "track accuracy|start error|span  error|SCORE  plain" || true
echo "(fs14, lap-sim profiles: 0.8075)"
python -u diag_tail.py --label "fs17 positions" --ok_only --scores "../feats/fs17_2025_*_scores.csv" | head -8

echo "===== C. reference bank on fs14 and fs17 ====="
for B in fs14 fs17; do
  PR=../feats/priors_val.pkl; [ $B = fs17 ] && PR=../feats/priors_val_cal.pkl
  python -u heldout_bank.py --mode eval --data_dir ../data --priors $PR --emb "../feats/emb_cpu_train_s*of4.npz" --yaw_dir ../feats/yaw_ens_h --gain 1.0 --cluster_csv ../feats/${B}_cluster.csv --tracks $H --preds ../feats/${B}_2025_hungarian.csv,../feats/${B}_2025_canadian.csv,../feats/${B}_2025_austrian.csv --ratio 2 --inl_s 0.5 --out ../feats/${B}_bank.csv | grep -vE "^\[ret\]|round [0-9]:"
done

echo "===== D. test files ====="
TP15=../feats/ho_v15test_2025_dutch.csv,../feats/ho_v15test_2025_miami.csv,../feats/ho_v15test_2025_são_paulo.csv
# v16b: bank on the v15/v16 held-out rows
python -u heldout_bank.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/yaw_ens --gain 1.0 --cluster_csv ../subs/sub_heldout_cluster_v15.csv --tracks $TT --preds $TP15 --config ../feats/fs14_bank_best.json --out ../subs/sub_heldout_bank_v16b.csv | grep -vE "^\[ret\]"
# v17: rebuilt profiles from the test clips themselves, then re-match + re-cluster
python -u calib_profile.py --priors ../feats/priors_full.pkl --priors_out ../feats/priors_full_cal.pkl --cluster_csv ../subs/sub_heldout_cluster_v15.csv --tracks $TT --preds $TP15 --yaw_dir ../feats/yaw_ens
for T in 2025_dutch 2025_miami 2025_são_paulo; do
  python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full_cal.pkl --yaw_dir ../feats/yaw_ens $MOPT --ids ../feats/ho_v15_test_unknown.txt --restrict_tracks $T --out ../feats/ho_v17test_$T.csv | tail -1
done
TP17=../feats/ho_v17test_2025_dutch.csv,../feats/ho_v17test_2025_miami.csv,../feats/ho_v17test_2025_são_paulo.csv
python -u heldout.py --mode test --data_dir ../data --emb "../feats/emb_cpu_validation_s*of3.npz" --ret_diag ../subs/sub_retrieval_cpu_v3_diag.csv --share_thr $THR --tracks $TT --preds $TP17 --out ../subs/sub_heldout_cluster_v17.csv | grep -E "assignment|agrees|wrote" || true
python -u heldout_bank.py --mode test --data_dir ../data --priors ../feats/priors_full_cal.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/yaw_ens --gain 1.0 --cluster_csv ../subs/sub_heldout_cluster_v17.csv --tracks $TT --preds $TP17 --config ../feats/fs17_bank_best.json --out ../subs/sub_heldout_bank_v17b.csv | grep -vE "^\[ret\]"
# seen circuits (joint) + each held-out version, then speed span on the seen rows
echo '{"w": 0.0, "path": "profile"}' > ../feats/ss_off.json
for V in v16b:sub_heldout_bank_v16b v17:sub_heldout_cluster_v17 v17b:sub_heldout_bank_v17b; do
  N=${V%%:*}; HF=../subs/${V#*:}.csv
  python -u retrieve.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --bank "../feats/emb_cpu_train_s*of4.npz" --query "../feats/emb_cpu_validation_s*of3.npz" --unknown_rule share --unknown_thr $JTHR --end_mode joint --fallback_csv $HF --out ../subs/tmp_$N.csv | tail -1
  python -u speed_span.py --mode test --priors ../feats/priors_full.pkl --pred ../subs/tmp_$N.csv --yaw_dir ../feats/yaw_ens --seen_cfg ../feats/ss_seen_ens_best.json --heldout_cfg ../feats/ss_off.json --heldout_csv $HF --out ../subs/sub_$N.csv | tail -1
done
echo "[v17] done"
EOP
