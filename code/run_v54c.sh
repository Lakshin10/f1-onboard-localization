#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v54c
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v54c (CPU, after v54s + v54t + v54a): round-2 self-trained yaw (st2) through the simulation chain, alignment at
#  heading sigma 2 / 2.5 (speed weight 0.5, appearance 20/40), then N-way fusion with cur / stn / stc.
#  Reference = v53 (stn+cur:mean, 0.8857). Gate +0.002 weighted, no circuit more than 0.005 below v53 -> test chains
#  for the sets the pick needs -> subs/final_v43_v54b.csv
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
source chain_test.sh
H=2025_hungarian,2025_canadian,2025_austrian
THR=$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['share'])")
echo "===== 0. round-2 yaw ensemble ====="
for S in _h ""; do
  python -u ens_yaw.py --dirs ../feats/yaw_st2${S}_s0,../feats/yaw_st2${S}_s1,../feats/yaw_st2${S}_s2 --out_dir ../feats/yaw_st2n${S} --min_models 2 | tail -1
  python -u mix_yaw.py --yaw_dir ../feats/yaw_st2n${S} --speed_dir ../feats/yaw_aens --out_dir ../feats/yaw_st2nm${S}
done
python - << 'EOF'
import glob, os, shutil
for S in ("_h", ""):
    base = f"../feats/yaw_mix3{S}"; d = f"../feats/yaw_st2nm{S}"
    have = {os.path.basename(f) for f in glob.glob(f"{base}/*.npz") if not os.path.basename(f).startswith("_")}
    got = {os.path.basename(f) for f in glob.glob(f"{d}/*.npz")}
    for f in have - got:
        shutil.copy2(os.path.join(base, f), os.path.join(d, f))
    print(f"[v54c] {d}: {len(got)} self-trained + {len(have - got)} filled")
EOF
echo "===== 1. TRUE heading ====="
python -u yaw_eval.py --dirs ../feats/yaw_mix3_h,../feats/yaw_stnm_h,../feats/yaw_st2nm_h --tracks $H
echo "===== 2. simulation chain with yaw_st2nm_h ====="
N=fsYst2
for T in 2025_hungarian 2025_canadian 2025_austrian; do
  python -u match.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --yaw_dir ../feats/yaw_st2nm_h --gain 1.0 --sigma 3 --sigma_v 0.05 --cauchy_c 15 --alpha_sim 0.50,1.40,46 --workers 22 --ids ../feats/fs14_unknown.txt --restrict_tracks $T --out ../feats/${N}_$T.csv --calib_out ../feats/${N}_calib_tmp.json > /dev/null < /dev/null
done
P=../feats/${N}_2025_hungarian.csv,../feats/${N}_2025_canadian.csv,../feats/${N}_2025_austrian.csv
python -u heldout.py --mode eval --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz" --ret_diag ../feats/ret_fs_val_diag.csv --share_thr $THR --tracks $H --preds $P --priors ../feats/priors_val.pkl --out ../feats/${N}_cluster.csv < /dev/null > /dev/null
python -u heldout_bank.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --emb "../feats/emb_cpu_train_s*of4.npz" --yaw_dir ../feats/yaw_st2nm_h --gain 1.0 --cluster_csv ../feats/${N}_cluster.csv --tracks $H --preds $P --ratio 2 --inl_s 0.5 --out ../feats/${N}_bank.csv < /dev/null | grep -E "best:" || true
for SH in 2 2.5; do
  python -u bank_align.py --mode eval --priors ../feats/priors_val.pkl --emb "../feats/emb_cpu_train_s*of4.npz" --yaw_dir ../feats/yaw_st2nm_h --base ../feats/${N}_bank.csv --tracks $H --w_apps 20,40 --deltas 5 --admit 0.3,0.5,0.7,0.9,1.0,1.0 --blends 0.5 --pblends 0 --min_round 6 --w_v 0.5 --sig_h $SH --workers 2 --out ../feats/fsZst2_h${SH}.csv < /dev/null > ../logs/v54_st2_h${SH}.txt 2>&1 &
done
wait
python - << 'EOF'
import json
R = {s: json.load(open(f"../feats/fsZst2_h{s}_best.json")) for s in ("2", "2.5")}
for s, r in R.items():
    print(f"  st2 sig_h {s}: w{r['w_app']:g} {r['variant']} {r['score_w']:.4f}  per {({k: round(v, 4) for k, v in r['per'].items()})}")
b = max(R, key=lambda s: R[s]["score_w"])
json.dump(dict(rows=f"../feats/fsZst2_h{b}.csv", cfg=f"../feats/fsZst2_h{b}_best.json"), open("../feats/v54_st2.json", "w"))
print(f"[v54c] st2 alignment: sig_h {b}")
EOF
SR=$(python -c "import json; print(json.load(open('../feats/v54_st2.json'))['rows'])")
SC=$(python -c "import json; print(json.load(open('../feats/v54_st2.json'))['cfg'])")
echo "===== 3. N-way fusion ====="
python -u fuse_pick.py --mode eval --priors ../feats/priors_val.pkl --sets cur=../feats/fsV_v0.5_h3.csv:../subs/sub_heldout_v51a.csv,stn=../feats/fsZstn_h2_v0.5.csv:../subs/sub_heldout_v53new.csv,stc=../feats/fsZstc_h2_v0.5.csv:../subs/sub_heldout_v54stc.csv,st2=$SR:../subs/sub_heldout_v54st2.csv --combos stn+cur,st2+cur,st2+stn+cur,stn+st2+cur,st2+stn+stc+cur,st2+cur+stc,cur+stn+st2 --ref_rows stn+cur:mean --gain 0.002 --pick ../feats/v54c_pick.json < /dev/null
GO=$(python -c "import json; print(1 if json.load(open('../feats/v54c_pick.json'))['go'] else 0)")
if [ "$GO" != "1" ]; then echo "[v54c] nothing beat v53 by +0.002 -> final_v43_v54b not written"; echo "[v54c] done"; exit 0; fi
NAMES=$(python -c "import json; print(' '.join(json.load(open('../feats/v54c_pick.json'))['names']))")
for n in $NAMES; do
  if [ $n = st2 ] && [ ! -f ../subs/sub_heldout_v54st2.csv ]; then echo "===== st2 test chain ====="; chain_test yaw_st2nm ../feats/fsYst2_bank_best.json $SC ../subs/sub_heldout_v54st2.csv v54st2; fi
  if [ $n = stc ] && [ ! -f ../subs/sub_heldout_v54stc.csv ]; then echo "===== stc test chain ====="; chain_test yaw_stcm ../feats/fsYstc_bank_best.json ../feats/fsZstc_h2_v0.5_best.json ../subs/sub_heldout_v54stc.csv v54stc; fi
done
python -u fuse_pick.py --mode test --priors ../feats/priors_full.pkl --pick ../feats/v54c_pick.json --out ../subs/sub_heldout_v54b.csv < /dev/null
final_from ../subs/sub_heldout_v54b.csv ../subs/final_v43_v54b.csv
echo "[v54c] done"
EOP
