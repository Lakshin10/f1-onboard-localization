#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v53
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v53 (CPU): make the self-trained yaw (v52: heading 6.25 -> 4.97 deg) pay off after the bank + alignment.
#  1. where the gain is lost: per-circuit score / circuit accuracy at each stage (matcher+clusters, bank, aligned)
#     for the current yaw vs NEW (stn) vs COMB (stc).
#  2. re-tune the alignment for the new yaw: heading sigma 2 / 2.5 / 3 x speed weight 0.5 / 1 x appearance 10/20/40
#     (the v51a setting was tuned for the noisier old yaw), on both NEW and COMB bank rows.
#  3. row fusion: average the current (v51a-setting) rows with the best new rows where both agree within 50 m.
#  Gate: >= 0.8819 + 0.002 weighted and no circuit below v51a by more than 0.005 -> test -> subs/final_v43_v53.csv
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
H=2025_hungarian,2025_canadian,2025_austrian
TT=2025_dutch,2025_miami,2025_são_paulo
THR=$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['share'])")
echo "===== 1. where is the yaw gain lost? ====="
python -u rows_eval.py --priors ../feats/priors_val.pkl --rows cur_clu=../feats/fsLa50_cluster.csv,cur_bank=../feats/fsM_bank.csv,cur_align=../feats/fsV_v0.5_h3.csv,stn_clu=../feats/fsYstn_cluster.csv,stn_bank=../feats/fsYstn_bank.csv,stn_align=../feats/fsYstn_align.csv,stc_clu=../feats/fsYstc_cluster.csv,stc_bank=../feats/fsYstc_bank.csv,stc_align=../feats/fsYstc_align.csv < /dev/null
echo "===== 2. alignment re-tuned for the new yaw ====="
for V in stn stc; do
  for SH in 2 2.5 3; do for WV in 0.5 1; do
    python -u bank_align.py --mode eval --priors ../feats/priors_val.pkl --emb "../feats/emb_cpu_train_s*of4.npz" --yaw_dir ../feats/yaw_${V}m_h --base ../feats/fsY${V}_bank.csv --tracks $H --w_apps 10,20,40 --deltas 5 --admit 0.3,0.5,0.7,0.9,1.0,1.0 --blends 0.5 --pblends 0 --min_round 6 --w_v $WV --sig_h $SH --workers 3 --out ../feats/fsZ${V}_h${SH}_v${WV}.csv < /dev/null > /dev/null 2>&1 &
  done; done
  wait
  echo "[v53] grid $V done"
done
python - << 'EOF'
import json, glob
ref = json.load(open("../feats/fsV_v0.5_h3_best.json"))
R = {f: json.load(open(f)) for f in sorted(glob.glob("../feats/fsZ*_best.json"))}
print(f"  v51a (current yaw): {ref['score_w']:.4f}  per {({k: round(v, 4) for k, v in ref['per'].items()})}")
for f, r in sorted(R.items(), key=lambda x: -x[1]["score_w"]):
    print(f"  {f.split('/')[-1][3:-10]:14s} w{r['w_app']:<3g} {r['variant']:5s}: {r['score_w']:.4f} ({r['score_w'] - ref['score_w']:+.4f})  per {({k: round(v, 4) for k, v in r['per'].items()})}")
f = max(R, key=lambda k: R[k]["score_w"])
json.dump(dict(best=f, rows=f.replace("_best.json", ".csv")), open("../feats/v53_tuned.json", "w"))
print(f"[v53] best re-tuned: {f}")
EOF
BT=$(python -c "import json; print(json.load(open('../feats/v53_tuned.json'))['rows'])")
echo "===== 3. fusion of current rows with the best re-tuned rows ($BT) ====="
python -u rows_eval.py --priors ../feats/priors_val.pkl --rows cur=../feats/fsV_v0.5_h3.csv,new=$BT --pairs cur+new,new+cur --table_out ../feats/v53_fuse_table.csv < /dev/null
python - << 'EOF'
import json, pandas as pd
ref = json.load(open("../feats/fsV_v0.5_h3_best.json")); t = json.load(open("../feats/v53_tuned.json"))
T = pd.read_csv("../feats/v53_fuse_table.csv").set_index("run"); cur = T.loc["cur"]
best, go = None, False
for run in ["new", "cur+new", "new+cur"]:
    r = T.loc[run]
    drop = max(cur[c] - r[c] for c in T.columns if c.startswith("sc_"))
    ok = r.score_w >= ref["score_w"] + 0.002 and drop <= 0.005
    print(f"  {run:8s} weighted {r.score_w:.4f} ({r.score_w - cur.score_w:+.4f} vs cur rows {cur.score_w:.4f}); worst circuit change {-drop:+.4f} -> {'PASS' if ok else 'no'}")
    if ok and (best is None or r.score_w > T.loc[best].score_w):
        best = run
json.dump(dict(go=best is not None, run=best, tuned=t["best"]), open("../feats/v53_pick.json", "w"))
print(f"[v53] pick: {best}")
EOF
RUN=$(python -c "import json; print(json.load(open('../feats/v53_pick.json'))['run'] or '')")
if [ -z "$RUN" ]; then echo "[v53] no variant passed -> final_v43_v53 not written"; echo "[v53] done"; exit 0; fi
CF=$(python -c "import json; print(json.load(open('../feats/v53_pick.json'))['tuned'])")
V=$(python -c "import json; print('stc' if 'fsZstc' in json.load(open('../feats/v53_pick.json'))['tuned'] else 'stn')")
echo "===== 4. test chain: yaw_${V}m, alignment $CF, rows $RUN ====="
for T in 2025_dutch 2025_miami 2025_são_paulo; do
  python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --yaw_dir ../feats/yaw_${V}m --gain 1.0 --sigma 3 --sigma_v 0.05 --cauchy_c 15 --alpha_sim 0.50,1.40,46 --workers 22 --ids ../feats/ho_v15_test_unknown.txt --restrict_tracks $T --out ../feats/ho_v53test_$T.csv < /dev/null | tail -1
done
TP=../feats/ho_v53test_2025_dutch.csv,../feats/ho_v53test_2025_miami.csv,../feats/ho_v53test_2025_são_paulo.csv
python -u heldout.py --mode test --data_dir ../data --emb "../feats/emb_cpu_validation_s*of3.npz" --ret_diag ../subs/sub_retrieval_cpu_v3_diag.csv --share_thr $THR --tracks $TT --preds $TP --out ../subs/sub_heldout_cluster_v53.csv < /dev/null | grep -E "assignment|agrees" || true
python -u heldout_bank.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/yaw_${V}m --gain 1.0 --cluster_csv ../subs/sub_heldout_cluster_v53.csv --tracks $TT --preds $TP --config ../feats/fsY${V}_bank_best.json --out ../subs/sub_heldout_bank_v53.csv < /dev/null | grep -E "changed" || true
python - << 'EOF'
import pandas as pd
keep = pd.read_csv("../subs/sub_heldout_bank_v33b.csv", encoding="utf-8").clip_id
b = pd.read_csv("../subs/sub_heldout_bank_v53.csv", encoding="utf-8").set_index("clip_id").reindex(keep)
cur = pd.read_csv("../subs/sub_heldout_v51a.csv", encoding="utf-8").set_index("clip_id").reindex(keep)
print(f"[v53] test base: {len(b)} clips; circuit agrees with v51a for {(b.track == cur.track).mean()*100:.1f}%; missing {b.track.isna().sum()}")
b.reset_index().to_csv("../subs/ho_base_v53.csv", index=False, encoding="utf-8")
EOF
python -u bank_align.py --mode test --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/yaw_${V}m --base ../subs/ho_base_v53.csv --tracks $TT --config $CF --out ../subs/sub_heldout_v53new.csv < /dev/null | grep --line-buffered -vE "^\[align\] cfg"
case $RUN in
  new) cp ../subs/sub_heldout_v53new.csv ../subs/sub_heldout_v53.csv ;;
  cur+new) python -u rows_eval.py --mode fuse --priors ../feats/priors_full.pkl --a ../subs/sub_heldout_v51a.csv --b ../subs/sub_heldout_v53new.csv --out ../subs/sub_heldout_v53.csv ;;
  new+cur) python -u rows_eval.py --mode fuse --priors ../feats/priors_full.pkl --a ../subs/sub_heldout_v53new.csv --b ../subs/sub_heldout_v51a.csv --out ../subs/sub_heldout_v53.csv ;;
esac
python - << 'EOF'
import pandas as pd
s = pd.read_csv("../subs/final_v43_v51a.csv", encoding="utf-8").set_index("clip_id")
h = pd.read_csv("../subs/sub_heldout_v53.csv", encoding="utf-8").set_index("clip_id")
old = s.reindex(h.index).copy(); s.loc[h.index, h.columns] = h.values
s.reset_index().to_csv("../subs/final_v43_v53.csv", index=False, encoding="utf-8")
print(f"[v53] final_v43_v53.csv: final_v43_v51a with {len(h)} unseen rows replaced; circuit changed {(old.track != h.track).sum()}, "
      f"start moved > 0.005 lap {(abs(old.fraction_start - h.fraction_start) > 0.005).sum()}")
EOF
echo "[v53] done"
EOP
