#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v23
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Held-out circuits with the FINE-TUNED descriptor (emb_ft: trained without Hungary/Canada/Austria,
# so the full-circuit simulation stays honest) for unknown detection, clustering/naming and the
# reference bank; yaw/speed from the 3-model ensemble (ens) and a 5-model ensemble (ens5 = + the two
# grouped-split sequence models). Seen rows from the all-data fine-tune (v22).
#   -> sub_v23.csv (ens), sub_v24.csv (ens5)
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
TT=2025_dutch,2025_miami,2025_são_paulo
MOPT="--gain 1.0 --sigma 3 --sigma_v 0.05 --cauchy_c 15 --workers 22"

echo "===== 0. sequence models selected on the grouped split: mirror vs no mirror ====="
python - << 'EOF'
import json, pandas as pd
for m in ("g0", "g1"):
    s = json.load(open(f"../feats/yaw_seq_{m}/_seq_summary.json"))
    v = pd.DataFrame(s["val"])
    print(f"--- yaw_seq_{m} ({'mirror' if m == 'g1' else 'no mirror'}), best epoch {s['epoch']}")
    print(v[[c for c in ["group", "n", "head_rms_med", "head_rms_p90", "dist_rel_med", "dist_err_med"] if c in v]].round(3).to_string(index=False))
EOF
python -u ens_yaw.py --dirs ../feats/yaw_seq,../feats/yaw_seq_s1,../feats/yaw_seq_s2,../feats/yaw_seq_g0,../feats/yaw_seq_g1 --out_dir ../feats/yaw_ens5 --min_models 3 | tail -1
python -u ens_yaw.py --dirs ../feats/yaw_seq_h,../feats/yaw_seq_s1,../feats/yaw_seq_s2,../feats/yaw_seq_g0,../feats/yaw_seq_g1 --out_dir ../feats/yaw_ens5_h --min_models 3 | tail -1

echo "===== 1. unknown-circuit detection on the full-circuit simulation: frozen vs fine-tuned ====="
python -u retrieve.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --bank ../feats/emb_ft_train.npz --ids ../feats/fs_ids.txt --exclude_bank_tracks $H --end_mode joint --out ../feats/ret_fs_ft_val.csv | grep -E "best unknown threshold" || true
echo "(frozen descriptor: share threshold 0.71, balanced acc ~0.99)"
THRF=$(python -c "import json; print(json.load(open('../feats/ret_fs_ft_val_thr.json'))['share'])")
python -u heldout.py --mode eval --data_dir ../data --emb ../feats/emb_ft_train.npz --ret_diag ../feats/ret_fs_ft_val_diag.csv --share_thr $THRF --unknown_ids_out ../feats/fsft_unknown.txt

echo "===== 2. held-out pipeline on the simulation with the fine-tuned descriptor ====="
for N in ens ens5; do
  YH=../feats/yaw_${N}_h
  for T in 2025_hungarian 2025_canadian 2025_austrian; do
    python -u match.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --yaw_dir $YH $MOPT --ids ../feats/fsft_unknown.txt --restrict_tracks $T --out ../feats/fsft_${N}_$T.csv --calib_out ../feats/fsft_calib_tmp.json > /dev/null
  done
  P=../feats/fsft_${N}_2025_hungarian.csv,../feats/fsft_${N}_2025_canadian.csv,../feats/fsft_${N}_2025_austrian.csv
  echo "--- $N: clustering + naming"
  python -u heldout.py --mode eval --data_dir ../data --emb ../feats/emb_ft_train.npz --ret_diag ../feats/ret_fs_ft_val_diag.csv --share_thr $THRF --tracks $H --preds $P --priors ../feats/priors_val.pkl --out ../feats/fsft_${N}_cluster.csv | grep -E "unknown clips|agrees|track accuracy|start error|span  error|SCORE  plain" || true
  echo "--- $N: + reference bank"
  python -u heldout_bank.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --emb ../feats/emb_ft_train.npz --yaw_dir $YH --gain 1.0 --cluster_csv ../feats/fsft_${N}_cluster.csv --tracks $H --preds $P --ratio 2 --inl_s 0.5 --out ../feats/fsft_${N}_bank.csv | grep -E "best:" || true
done
echo "(frozen descriptor, same matcher (Cauchy 15, ens): see the cauchy_c 15 row of the f1_v19 log; fs14 + bank 0.8116)"

echo "===== 3. test ====="
python -u heldout.py --mode test --data_dir ../data --emb ../feats/emb_ft_validation.npz --ret_diag ../subs/ret_ft_test_diag.csv --share_thr $THRF --unknown_ids_out ../feats/ho_v23_test_unknown.txt
for N in ens ens5; do
  Y=../feats/yaw_$N; [ $N = ens ] && V=v23 || V=v24
  for T in 2025_dutch 2025_miami 2025_são_paulo; do
    python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --yaw_dir $Y $MOPT --ids ../feats/ho_v23_test_unknown.txt --restrict_tracks $T --out ../feats/ho_${V}test_$T.csv | tail -1
  done
  P=../feats/ho_${V}test_2025_dutch.csv,../feats/ho_${V}test_2025_miami.csv,../feats/ho_${V}test_2025_são_paulo.csv
  python -u heldout.py --mode test --data_dir ../data --emb ../feats/emb_ft_validation.npz --ret_diag ../subs/ret_ft_test_diag.csv --share_thr $THRF --tracks $TT --preds $P --out ../subs/sub_heldout_cluster_$V.csv | grep -E "assignment|agrees|sizes|wrote" || true
  python -u heldout_bank.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --emb ../feats/emb_ft_validation.npz --yaw_dir $Y --gain 1.0 --cluster_csv ../subs/sub_heldout_cluster_$V.csv --tracks $TT --preds $P --config ../feats/fsft_${N}_bank_best.json --out ../subs/sub_heldout_bank_$V.csv | grep -E "changed" || true
  V=$V python - << 'EOF'
import os, pandas as pd
V = os.environ["V"]
seen = pd.read_csv("../subs/ret_ftall_test.csv", encoding="utf-8").set_index("clip_id")
ho = pd.read_csv(f"../subs/sub_heldout_bank_{V}.csv", encoding="utf-8").set_index("clip_id")
out = seen.copy(); out.loc[ho.index, ho.columns] = ho.values
out.reset_index().to_csv(f"../subs/tmp_{V}.csv", index=False, encoding="utf-8")
old = set(pd.read_csv("../subs/sub_heldout_bank_v19.csv").clip_id)
print(f"[{V}] held-out rows {len(ho)} ({100*len(ho)/len(out):.1f}% of test; v19 had {len(old)}), overlap with v19 set {len(old & set(ho.index))}")
EOF
  python -u speed_span.py --mode test --priors ../feats/priors_full.pkl --pred ../subs/tmp_$V.csv --yaw_dir $Y --seen_cfg ../feats/ss_w0.75.json --heldout_cfg ../feats/ss_off.json --heldout_csv ../subs/sub_heldout_bank_$V.csv --out ../subs/sub_$V.csv | tail -1
done
echo "[v23] done"
EOP
