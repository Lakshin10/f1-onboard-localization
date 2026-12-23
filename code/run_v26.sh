#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v26
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v26: audio+flow speed (yaw_seq_a: 2.4% / 3.7% distance error on other sessions / unseen circuits,
# vs 4.1% / 7.6% flow only) in (a) the seen span and (b) the held-out matcher + bank.
# Yaw stays from the 3-model ensemble; only the speed is replaced (yaw_mix*).
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
TT=2025_dutch,2025_miami,2025_são_paulo
THR=$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['share'])")
echo "===== 0. yaw (ensemble) + speed (audio model) ====="
python -u mix_yaw.py --yaw_dir ../feats/yaw_ens --speed_dir ../feats/yaw_seq_a --out_dir ../feats/yaw_mix
python -u mix_yaw.py --yaw_dir ../feats/yaw_ens_h --speed_dir ../feats/yaw_seq_a --out_dir ../feats/yaw_mix_h

echo "===== 1. seen span: weight of the audio speed (grouped split, fine-tuned retrieval rows) ====="
python -u speed_span.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --pred ../feats/ret_grp_ft_val.csv --yaw_dir ../feats/yaw_seq_a --out ../feats/ss_seen_a.csv --label "seen, audio speed, grouped split" < /dev/null
python -u speed_span.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --pred ../feats/ret_grp_ft_val.csv --yaw_dir ../feats/yaw_seq_g1 --out ../feats/ss_seen_g1.csv --label "seen, flow-only speed, grouped split (reference)" < /dev/null | grep "best"

echo "===== 2. held-out matcher with the audio speed (full-circuit simulation, frozen-descriptor pipeline) ====="
for V in 0.05 0.03 0.02; do
  for T in 2025_hungarian 2025_canadian 2025_austrian; do
    python -u match.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --yaw_dir ../feats/yaw_mix_h --gain 1.0 --sigma 3 --sigma_v $V --cauchy_c 15 --workers 22 --ids ../feats/fs14_unknown.txt --restrict_tracks $T --out ../feats/fsA${V}_$T.csv --calib_out ../feats/fsA_calib_tmp.json > /dev/null < /dev/null
  done
  python -u heldout.py --mode eval --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz" --ret_diag ../feats/ret_fs_val_diag.csv --share_thr $THR --tracks $H --preds ../feats/fsA${V}_2025_hungarian.csv,../feats/fsA${V}_2025_canadian.csv,../feats/fsA${V}_2025_austrian.csv --priors ../feats/priors_val.pkl --out ../feats/fsA${V}_cluster.csv < /dev/null > /dev/null
  echo "[grid] sigma_v $V done"
done
python - << 'EOF'
import glob, json, numpy as np, pandas as pd
w = pd.read_csv("../feats/w_ho.csv").set_index("clip_id").w
rows = []
for f in ["../feats/fsR15_cluster_scores.csv"] + sorted(glob.glob("../feats/fsA*_cluster_scores.csv")):
    sc = pd.read_csv(f).set_index("clip_id"); ww = w.reindex(sc.index).fillna(0).to_numpy(); ok = sc.track_ok.to_numpy(bool)
    rows.append(dict(run=f.split("/")[-1].replace("_cluster_scores.csv", ""), score=sc.score.mean(), score_w=np.average(sc.score, weights=ww),
                     start_gt100=((sc.e_start_m > 100) & ok).mean(), start_med=sc.e_start_m[ok].median(),
                     span_med=sc.e_span_m[ok].median(), s_span=sc.s_span[ok].mean(), s_path=sc.s_path[ok].mean()))
t = pd.DataFrame(rows)
print("\n==== held-out (full-circuit simulation): fsR15 = flow speed (current), fsA* = audio speed with sigma_v ====")
print(t.round(4).to_string(index=False))
b = t[t.run != "fsR15"].sort_values("score_w").iloc[-1]
json.dump({"sigma_v": float(b.run.replace("fsA", "")), "gain_w": float(b.score_w - t[t.run == "fsR15"].score_w.iloc[0])}, open("../feats/v26_best.json", "w"))
print(f"[v26] best: {b.run}  ({b.score_w - t[t.run == 'fsR15'].score_w.iloc[0]:+.4f} weighted vs flow speed)")
EOF
V=$(python -c "import json; print(json.load(open('../feats/v26_best.json'))['sigma_v'])")
P=../feats/fsA${V}_2025_hungarian.csv,../feats/fsA${V}_2025_canadian.csv,../feats/fsA${V}_2025_austrian.csv
python -u heldout_bank.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --emb "../feats/emb_cpu_train_s*of4.npz" --yaw_dir ../feats/yaw_mix_h --gain 1.0 --cluster_csv ../feats/fsA${V}_cluster.csv --tracks $H --preds $P --ratio 2 --inl_s 0.5 --out ../feats/fsA_bank.csv < /dev/null | grep -E "best:" || true

echo "===== 3. test ====="
for T in 2025_dutch 2025_miami 2025_são_paulo; do
  python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --yaw_dir ../feats/yaw_mix --gain 1.0 --sigma 3 --sigma_v $V --cauchy_c 15 --workers 22 --ids ../feats/ho_v15_test_unknown.txt --restrict_tracks $T --out ../feats/ho_v26test_$T.csv < /dev/null | tail -1
done
TP=../feats/ho_v26test_2025_dutch.csv,../feats/ho_v26test_2025_miami.csv,../feats/ho_v26test_2025_são_paulo.csv
python -u heldout.py --mode test --data_dir ../data --emb "../feats/emb_cpu_validation_s*of3.npz" --ret_diag ../subs/sub_retrieval_cpu_v3_diag.csv --share_thr $THR --tracks $TT --preds $TP --out ../subs/sub_heldout_cluster_v26.csv < /dev/null | grep -E "assignment|agrees|wrote" || true
python -u heldout_bank.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/yaw_mix --gain 1.0 --cluster_csv ../subs/sub_heldout_cluster_v26.csv --tracks $TT --preds $TP --config ../feats/fsA_bank_best.json --out ../subs/sub_heldout_bank_v26.csv < /dev/null | grep -E "changed" || true
python - << 'EOF'
import pandas as pd
seen = pd.read_csv("../subs/ret_ftall_test.csv", encoding="utf-8").set_index("clip_id")
for tag, hf in (("v26", "../subs/sub_heldout_bank_v26.csv"), ("v26s", "../subs/sub_heldout_bank_v19.csv")):
    ho = pd.read_csv(hf, encoding="utf-8").set_index("clip_id")
    out = seen.copy(); out.loc[ho.index, ho.columns] = ho.values
    out.reset_index().to_csv(f"../subs/tmp_{tag}.csv", index=False, encoding="utf-8")
    print(f"[{tag}] held-out rows from {hf}")
EOF
for TAG in v26 v26s; do
  HF=../subs/sub_heldout_bank_v26.csv; [ $TAG = v26s ] && HF=../subs/sub_heldout_bank_v19.csv
  python -u speed_span.py --mode test --priors ../feats/priors_full.pkl --pred ../subs/tmp_$TAG.csv --yaw_dir ../feats/yaw_seq_a --seen_cfg ../feats/ss_seen_a_best.json --heldout_cfg ../feats/ss_off.json --heldout_csv $HF --out ../subs/sub_$TAG.csv < /dev/null | tail -1
done
echo "[v26] done  (sub_v26 = audio speed everywhere; sub_v26s = audio speed on seen span only, v19 held-out)"
EOP
