#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v51
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v51 (CPU): two unseen candidates on top of final_v43_v44 (public 0.89492).
#  (a) speed weight 0.5 (v50 best, sim 0.8819 vs v44 0.8801) on test -> subs/final_v43_v51a.csv (written regardless)
#  (b) descriptor fusion: frozen DINOv2-S + fine-tuned DINOv2-B (fused cosine = (1-wb) cos_S + wb cos_B), wb 0.3/0.5,
#      speed weight 0.5/1, appearance weight 10/20/40, hyb/align/avg, span blend 0.5. Gate: >= 0.8801 + 0.002 and all
#      3 circuits >= v44 -> test -> subs/final_v43_v51b.csv
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
H=2025_hungarian,2025_canadian,2025_austrian
TT=2025_dutch,2025_miami,2025_são_paulo
mk(){ python - "$1" "$2" << 'EOF'
import sys, pandas as pd
s = pd.read_csv("../subs/final_v43_v44.csv", encoding="utf-8").set_index("clip_id")
h = pd.read_csv(sys.argv[1], encoding="utf-8").set_index("clip_id")
old = s.reindex(h.index).copy(); s.loc[h.index, h.columns] = h.values
s.reset_index().to_csv(sys.argv[2], index=False, encoding="utf-8")
print(f"[v51] {sys.argv[2]}: final_v43_v44 with {len(h)} unseen rows replaced; start moved > 0.005 lap for {(abs(old.fraction_start - h.fraction_start) > 0.005).sum()}")
EOF
}
echo "===== (a) speed weight 0.5 on test ====="
python -u bank_align.py --mode test --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/yaw_mix3 --base ../subs/ho_base_v38.csv --tracks $TT --config "../feats/fsV_v0.5_h3_best.json" --out ../subs/sub_heldout_v51a.csv < /dev/null | grep --line-buffered -vE "^\[align\] cfg"
mk ../subs/sub_heldout_v51a.csv ../subs/final_v43_v51a.csv
echo "===== (b) descriptor fusion: build fused embeddings ====="
for WB in 0.3 0.5; do
  python -u fuse_emb.py --a "../feats/emb_cpu_train_s*of4.npz" --b ../feats/emb_ft_train.npz --wb $WB --rows ../feats/fsM_bank.csv --out ../feats/emb_fuse${WB}_sim.npz < /dev/null &
  python -u fuse_emb.py --a "../feats/emb_cpu_validation_s*of3.npz" --b ../feats/emb_ftall_validation.npz --wb $WB --rows ../subs/ho_base_v38.csv --out ../feats/emb_fuse${WB}_test.npz < /dev/null &
  wait
done
echo "===== (b) simulation ====="
for WB in 0.3 0.5; do for WV in 0.5 1; do
  python -u bank_align.py --mode eval --priors ../feats/priors_val.pkl --emb ../feats/emb_fuse${WB}_sim.npz --yaw_dir ../feats/yaw_mix3_h --base ../feats/fsM_bank.csv --tracks $H --w_apps 10,20,40 --deltas 5 --admit 0.3,0.5,0.7,0.9,1.0,1.0 --blends 0.5 --pblends 0 --min_round 5 --w_v $WV --workers 3 --out ../feats/fsW_f${WB}_v${WV}.csv < /dev/null > ../logs/v51_f${WB}_v${WV}.txt 2>&1 &
done; done
wait
for f in ../logs/v51_f*_v*.txt; do echo "--- $f"; grep -A8 "best per w ====" $f; grep "^\[align\] best" $f; done
python - << 'EOF'
import json, glob
v44 = json.load(open("../feats/fsR_cpu_align_best.json"))
R = {f: json.load(open(f)) for f in sorted(glob.glob("../feats/fsW_f*_v*_best.json"))}
for f, r in R.items():
    print(f"[v51] {f.split('/')[-1][:-10]:12s} w{r['w_app']:g} r{r['round']} {r['variant']}: {r['score_w']:.4f}  per {({k: round(v, 4) for k, v in r['per'].items()})}")
f = max(R, key=lambda k: R[k]["score_w"]); b = R[f]
per_ok = all(b["per"][k] >= v44["per"][k] for k in b["per"])
go = b["score_w"] >= v44["score_w"] + 0.002 and per_ok
print(f"[v51] fusion best {f}: {b['score_w']:.4f} vs v44 {v44['score_w']:.4f} ({b['score_w'] - v44['score_w']:+.4f}), all circuits >= v44: {per_ok} -> go {go}")
json.dump(dict(go=go, cfg=f, emb_test=f.replace("fsW_f", "emb_fuse").split("_v")[0] + "_test.npz"), open("../feats/v51_best.json", "w"))
EOF
GO=$(python -c "import json; print(1 if json.load(open('../feats/v51_best.json'))['go'] else 0)")
if [ "$GO" != "1" ]; then echo "[v51] fusion: no gain -> final_v43_v51b not written"; echo "[v51] done"; exit 0; fi
CF=$(python -c "import json; print(json.load(open('../feats/v51_best.json'))['cfg'])")
ET=$(python -c "import json; print(json.load(open('../feats/v51_best.json'))['emb_test'])")
echo "===== (b) test with $CF / $ET ====="
python -u bank_align.py --mode test --priors ../feats/priors_full.pkl --emb $ET --yaw_dir ../feats/yaw_mix3 --base ../subs/ho_base_v38.csv --tracks $TT --config $CF --out ../subs/sub_heldout_v51b.csv < /dev/null | grep --line-buffered -vE "^\[align\] cfg"
mk ../subs/sub_heldout_v51b.csv ../subs/final_v43_v51b.csv
echo "[v51] done"
EOP
