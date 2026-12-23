#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v52c
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v52c (CPU, after v52s + v52t): self-trained yaw through the whole unseen chain.
#  yaw variants: NEW = mean of the 3 self-trained seeds; COMB = mean of (current 6-model yaw, NEW); speed always from
#  the audio ensemble (as now). 1. TRUE heading error on Hungary/Canada/Austria (current vs NEW vs COMB).
#  2. simulation chain per variant (matcher 0.50-1.40 -> clusters -> bank -> alignment at the v51a setting) vs 0.8819.
#  3. gate +0.002 and all 3 circuits >= v51a -> same chain on test -> subs/final_v43_v52.csv (= final_v43_v51a with
#     the new unseen rows).
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
H=2025_hungarian,2025_canadian,2025_austrian
TT=2025_dutch,2025_miami,2025_são_paulo
THR=$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['share'])")
ARGS=$(python cfg_args.py ../feats/fsV_v0.5_h3_best.json)
echo "===== 0. yaw ensembles ====="
for S in _h ""; do
  python -u ens_yaw.py --dirs ../feats/yaw_st${S}_s0,../feats/yaw_st${S}_s1,../feats/yaw_st${S}_s2 --out_dir ../feats/yaw_stn${S} --min_models 2 | tail -1
  python -u ens_yaw.py --dirs ../feats/yaw_y6${S},../feats/yaw_stn${S} --out_dir ../feats/yaw_stc${S} --min_models 2 | tail -1
  for V in stn stc; do python -u mix_yaw.py --yaw_dir ../feats/yaw_${V}${S} --speed_dir ../feats/yaw_aens --out_dir ../feats/yaw_${V}m${S}; done
done
# the self-trained models only predicted the unseen-circuit clips; every other clip (e.g. seen clips routed to the
# unseen branch) keeps its current yaw, so the matcher sees the same clip set as before
python - << 'EOF'
import glob, os, shutil
for S in ("_h", ""):
    base = f"../feats/yaw_mix3{S}"
    have = {os.path.basename(f) for f in glob.glob(f"{base}/*.npz") if not os.path.basename(f).startswith("_")}
    for V in ("stn", "stc"):
        d = f"../feats/yaw_{V}m{S}"; got = {os.path.basename(f) for f in glob.glob(f"{d}/*.npz")}
        miss = have - got
        for f in miss:
            shutil.copy2(os.path.join(base, f), os.path.join(d, f))
        print(f"[v52] {d}: {len(got)} self-trained clips + {len(miss)} filled from {base}")
EOF
echo "===== 1. TRUE heading error on the simulation's unseen circuits ====="
python -u yaw_eval.py --dirs ../feats/yaw_mix3_h,../feats/yaw_stnm_h,../feats/yaw_stcm_h --tracks $H
echo "===== 2. simulation chain (NEW and COMB in parallel) ====="
chain_sim(){ V=$1; N=fsY$V
  for T in 2025_hungarian 2025_canadian 2025_austrian; do
    python -u match.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --yaw_dir ../feats/yaw_${V}m_h --gain 1.0 --sigma 3 --sigma_v 0.05 --cauchy_c 15 --alpha_sim 0.50,1.40,46 --workers 11 --ids ../feats/fs14_unknown.txt --restrict_tracks $T --out ../feats/${N}_$T.csv --calib_out ../feats/${N}_calib_tmp.json > /dev/null < /dev/null
  done
  P=../feats/${N}_2025_hungarian.csv,../feats/${N}_2025_canadian.csv,../feats/${N}_2025_austrian.csv
  python -u heldout.py --mode eval --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz" --ret_diag ../feats/ret_fs_val_diag.csv --share_thr $THR --tracks $H --preds $P --priors ../feats/priors_val.pkl --out ../feats/${N}_cluster.csv < /dev/null > /dev/null
  python -u heldout_bank.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --emb "../feats/emb_cpu_train_s*of4.npz" --yaw_dir ../feats/yaw_${V}m_h --gain 1.0 --cluster_csv ../feats/${N}_cluster.csv --tracks $H --preds $P --ratio 2 --inl_s 0.5 --out ../feats/${N}_bank.csv < /dev/null > ../logs/v52_${V}_bank.txt 2>&1
  python -u bank_align.py --mode eval --priors ../feats/priors_val.pkl --emb "../feats/emb_cpu_train_s*of4.npz" --yaw_dir ../feats/yaw_${V}m_h --base ../feats/${N}_bank.csv --tracks $H $ARGS --workers 1 --out ../feats/${N}_align.csv < /dev/null > ../logs/v52_${V}_align.txt 2>&1
  echo "[v52] sim chain $V done"
}
chain_sim stn &
chain_sim stc &
wait
python - << 'EOF'
import json, numpy as np, pandas as pd
w = pd.read_csv("../feats/w_ho.csv").set_index("clip_id").w
ref = json.load(open("../feats/fsV_v0.5_h3_best.json"))
print(f"  v51a setting (current yaw): aligned {ref['score_w']:.4f}  per {({k: round(v, 4) for k, v in ref['per'].items()})}")
sc0 = pd.read_csv("../feats/fsLa50_cluster_scores.csv").set_index("clip_id")
m0 = np.average(sc0.score, weights=w.reindex(sc0.index).fillna(0).to_numpy())
best = None
for V in ("stn", "stc"):
    N = f"fsY{V}"
    try:
        sc = pd.read_csv(f"../feats/{N}_cluster_scores.csv").set_index("clip_id")
        m = np.average(sc.score, weights=w.reindex(sc.index).fillna(0).to_numpy())
        b = json.load(open(f"../feats/{N}_align_best.json"))
    except Exception as e:
        print(f"  {V}: failed ({e})"); continue
    per_ok = all(b["per"][k] >= ref["per"][k] for k in b["per"])
    print(f"  {V}: matcher+clusters {m:.4f} (current yaw: {m0:.4f}) -> aligned {b['score_w']:.4f} ({b['score_w'] - ref['score_w']:+.4f})  "
          f"per {({k: round(v, 4) for k, v in b['per'].items()})}  all circuits >= v51a: {per_ok}")
    if b["score_w"] >= ref["score_w"] + 0.002 and per_ok and (best is None or b["score_w"] > best[1]):
        best = (V, b["score_w"])
json.dump(dict(go=best is not None, var=best[0] if best else None), open("../feats/v52_pick.json", "w"))
print(f"[v52] pick: {best}")
EOF
V=$(python -c "import json; b = json.load(open('../feats/v52_pick.json')); print(b['var'] or '')")
if [ -z "$V" ]; then echo "[v52] self-trained yaw: no gain -> final_v43_v52 not written"; echo "[v52] done"; exit 0; fi
echo "===== 3. test chain with yaw_${V}m ====="
for T in 2025_dutch 2025_miami 2025_são_paulo; do
  python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --yaw_dir ../feats/yaw_${V}m --gain 1.0 --sigma 3 --sigma_v 0.05 --cauchy_c 15 --alpha_sim 0.50,1.40,46 --workers 22 --ids ../feats/ho_v15_test_unknown.txt --restrict_tracks $T --out ../feats/ho_v52test_$T.csv < /dev/null | tail -1
done
TP=../feats/ho_v52test_2025_dutch.csv,../feats/ho_v52test_2025_miami.csv,../feats/ho_v52test_2025_são_paulo.csv
python -u heldout.py --mode test --data_dir ../data --emb "../feats/emb_cpu_validation_s*of3.npz" --ret_diag ../subs/sub_retrieval_cpu_v3_diag.csv --share_thr $THR --tracks $TT --preds $TP --out ../subs/sub_heldout_cluster_v52.csv < /dev/null | grep -E "assignment|agrees" || true
python -u heldout_bank.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/yaw_${V}m --gain 1.0 --cluster_csv ../subs/sub_heldout_cluster_v52.csv --tracks $TT --preds $TP --config ../feats/fsY${V}_bank_best.json --out ../subs/sub_heldout_bank_v52.csv < /dev/null | grep -E "changed" || true
python - << 'EOF'
import pandas as pd
keep = pd.read_csv("../subs/sub_heldout_bank_v33b.csv", encoding="utf-8").clip_id
b = pd.read_csv("../subs/sub_heldout_bank_v52.csv", encoding="utf-8").set_index("clip_id").reindex(keep)
cur = pd.read_csv("../subs/sub_heldout_v51a.csv", encoding="utf-8").set_index("clip_id").reindex(keep)
print(f"[v52] test base: {len(b)} unseen-routed clips; circuit agrees with v51a for {(b.track == cur.track).mean()*100:.1f}%; missing {b.track.isna().sum()}")
b.reset_index().to_csv("../subs/ho_base_v52.csv", index=False, encoding="utf-8")
EOF
python -u bank_align.py --mode test --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/yaw_${V}m --base ../subs/ho_base_v52.csv --tracks $TT --config ../feats/fsY${V}_align_best.json --out ../subs/sub_heldout_v52.csv < /dev/null | grep --line-buffered -vE "^\[align\] cfg"
python - << 'EOF'
import pandas as pd
s = pd.read_csv("../subs/final_v43_v51a.csv", encoding="utf-8").set_index("clip_id")
h = pd.read_csv("../subs/sub_heldout_v52.csv", encoding="utf-8").set_index("clip_id")
old = s.reindex(h.index).copy(); s.loc[h.index, h.columns] = h.values
s.reset_index().to_csv("../subs/final_v43_v52.csv", index=False, encoding="utf-8")
print(f"[v52] final_v43_v52.csv: final_v43_v51a with {len(h)} unseen rows replaced; circuit changed {(old.track != h.track).sum()}, "
      f"start moved > 0.005 lap {(abs(old.fraction_start - h.fraction_start) > 0.005).sum()}")
EOF
echo "[v52] done"
EOP
