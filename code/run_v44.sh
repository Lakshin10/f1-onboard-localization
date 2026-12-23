#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v44
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v44 (CPU): UNSEEN alignment with the seen-side lessons. Simulation grid per descriptor (cpu = frozen DINOv2-S, the
#  current one; ft = fine-tuned DINOv2-B grouped model, never trained on Hungary/Canada/Austria): appearance weight
#  20/40/80/160/320 x rounds 4-6 x variants align/avg/hyb x span blend 0/0.25/0.5/0.75 x path blend 0/0.5.
#  Reference = the v39 setting (cpu, w20_d5_r6_align_p0_b0, 0.8756). Gate: +0.002 weighted and all 3 circuits >= ref
#  -> test -> sub_heldout_align_v44.csv, sub_v44.csv (= sub_v42 with these unseen rows). Writes feats/v44_pick.json
#  (used by v46 / v47 / v50) either way.
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/ln2614/f1/code
H=2025_hungarian,2025_canadian,2025_austrian
TT=2025_dutch,2025_miami,2025_são_paulo
for DESC in cpu ft; do
  if [ $DESC = cpu ]; then ES="../feats/emb_cpu_train_s*of4.npz"; else ES=../feats/emb_ft_train.npz; fi
  echo "===== 1. simulation, descriptor $DESC ====="
  python -u bank_align.py --mode eval --priors ../feats/priors_val.pkl --emb "$ES" --yaw_dir ../feats/yaw_mix3_h --base ../feats/fsM_bank.csv --tracks $H --w_apps 20,40,80,160,320 --deltas 5 --admit 0.3,0.5,0.7,0.9,1.0,1.0 --blends 0,0.25,0.5,0.75 --pblends 0,0.5 --min_round 4 --ref w20_d5_r6_align_p0_b0 --workers 5 --out ../feats/fsR_${DESC}_align.csv < /dev/null | grep --line-buffered -vE "^\[align\] cfg|^\[align\] 2025"
done
python - << 'EOF'
import json, pandas as pd
P = {}
for d in ("cpu", "ft"):
    try:
        P[d] = json.load(open(f"../feats/fsR_{d}_align_best.json"))
    except Exception as e:
        print(f"[v44] {d}: no result ({e})")
ref = pd.read_csv("../feats/fsR_cpu_align_table.csv"); ref = ref[ref.run == "w20_d5_r6_align_p0_b0"].iloc[0]
d = max(P, key=lambda k: P[k]["score_w"]); b = P[d]
per_ok = all(b["per"][c[3:]] >= ref[c] for c in ref.index if c.startswith("sc_"))
go = b["score_w"] >= ref.score_w + 0.002 and per_ok
for k, v in P.items():
    print(f"[v44] {k}: best w{v['w_app']:g} r{v['round']} {v['variant']} blend {v['blend']} pblend {v['pblend']} -> {v['score_w']:.4f}")
print(f"[v44] reference (v39 setting) {ref.score_w:.4f}; pick {d} {b['score_w']:.4f} ({b['score_w'] - ref.score_w:+.4f}), all circuits >= ref: {per_ok} -> go {go}")
emb = {"cpu": ("../feats/emb_cpu_train_s*of4.npz", "../feats/emb_cpu_validation_s*of3.npz"), "ft": ("../feats/emb_ft_train.npz", "../feats/emb_ftall_validation.npz")}
pick = dict(desc=d, emb_sim=emb[d][0], emb_test=emb[d][1], cfg=f"../feats/fsR_{d}_align_best.json", go=bool(go), ref_w=float(ref.score_w),
            score_w=float(b["score_w"]) if go else float(ref.score_w),
            sim_rows=f"../feats/fsR_{d}_align.csv" if go else "../feats/fsP_align.csv",
            test_rows="../subs/sub_heldout_align_v44.csv" if go else "../subs/sub_heldout_align_v39.csv")
if not go:   # fall back to the v39 setting for the downstream jobs
    pick.update(desc="cpu", emb_sim=emb["cpu"][0], emb_test=emb["cpu"][1], cfg="../feats/fsP_align_best.json")
json.dump(pick, open("../feats/v44_pick.json", "w"), indent=1)
print(f"[v44] pick -> ../feats/v44_pick.json: {pick}")
EOF
GO=$(python -c "import json; print(1 if json.load(open('../feats/v44_pick.json'))['go'] else 0)")
if [ "$GO" != "1" ]; then echo "[v44] no gain over the v39 setting -> keep v39 unseen rows"; echo "[v44] done"; exit 0; fi
ET=$(python -c "import json; print(json.load(open('../feats/v44_pick.json'))['emb_test'])")
CF=$(python -c "import json; print(json.load(open('../feats/v44_pick.json'))['cfg'])")
echo "===== 2. test -> sub_v44 ====="
python -u bank_align.py --mode test --priors ../feats/priors_full.pkl --emb "$ET" --yaw_dir ../feats/yaw_mix3 --base ../subs/ho_base_v38.csv --tracks $TT --config $CF --out ../subs/sub_heldout_align_v44.csv < /dev/null | grep --line-buffered -vE "^\[align\] cfg"
python - << 'EOF'
import pandas as pd
s = pd.read_csv("../subs/sub_v42.csv", encoding="utf-8").set_index("clip_id")
h = pd.read_csv("../subs/sub_heldout_align_v44.csv", encoding="utf-8").set_index("clip_id")
old = s.reindex(h.index).copy(); s.loc[h.index, h.columns] = h.values
s.reset_index().to_csv("../subs/sub_v44.csv", index=False, encoding="utf-8")
print(f"[v44] sub_v44.csv = sub_v42 seen + new unseen rows; vs v39 unseen: start moved > 0.005 lap {(abs(old.fraction_start - h.fraction_start) > 0.005).sum()} of {len(h)}")
EOF
echo "[v44] done"
EOP
