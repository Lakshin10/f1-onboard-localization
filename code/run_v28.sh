#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v28
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v28: 3-model AUDIO ensemble (yaw_seq_a, a2, a3) ->
#   seen span: fused speed (geo-mean flow ensemble x audio ensemble), weight 0.5
#   held-out: matcher speed term from the audio ensemble, sigma_v grid incl. larger values; bank
#   diagnostics: label-free test agreement; YAW ORACLE on the simulation (true heading) = yaw headroom
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
set -e
H=2025_hungarian,2025_canadian,2025_austrian
TT=2025_dutch,2025_miami,2025_são_paulo
THR=$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['share'])")
echo "===== 0. audio ensemble and fused speed ====="
python -u ens_yaw.py --dirs ../feats/yaw_seq_a,../feats/yaw_seq_a2,../feats/yaw_seq_a3 --out_dir ../feats/yaw_aens --min_models 2 | tail -1
python -u mix_yaw.py --yaw_dir ../feats/yaw_ens --speed_dir ../feats/yaw_aens --out_dir ../feats/yaw_mix2
python -u mix_yaw.py --yaw_dir ../feats/yaw_ens_h --speed_dir ../feats/yaw_aens --out_dir ../feats/yaw_mix2_h
python - << 'EOF'
import glob, os, numpy as np, pandas as pd, unicodedata
os.makedirs("../feats/yaw_fused2", exist_ok=True); n = 0
for f in glob.glob("../feats/yaw_ens/*.npz"):
    c = os.path.basename(f); g = "../feats/yaw_aens/" + c; z = dict(np.load(f))
    if os.path.exists(g):
        s = np.load(g)["speed"]; k = min(len(s), len(z["speed"]))
        z["speed"] = np.concatenate([np.sqrt(np.maximum(s[:k], 1) * np.maximum(z["speed"][:k], 1)), z["speed"][k:]]); n += 1
    np.savez_compressed("../feats/yaw_fused2/" + c, **z)
print(f"[v28] fused2 speed for {n} clips")
# yaw oracle for the simulation: true heading per flow step + audio-ensemble speed
nfc = lambda x: unicodedata.normalize("NFC", x)
os.makedirs("../feats/yaw_oracle_h", exist_ok=True)
ids = [os.path.basename(f)[:-4] for f in glob.glob("../feats/yaw_mix2_h/*.npz")]
tel = pd.read_csv("../data/train_telemetry.csv", usecols=["clip_id", "t_s", "heading_deg"])
tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id"); m = 0
for c in ids:
    if c not in tel.groups: continue
    z = dict(np.load(f"../feats/yaw_mix2_h/{c}.npz")); g = tel.get_group(c)
    h = np.interp(z["t"][: len(z["yaw"]) + 1], g.t_s.to_numpy(), np.unwrap(np.radians(g.heading_deg.to_numpy())) * 180 / np.pi)
    z["yaw"] = np.diff(h); np.savez_compressed(f"../feats/yaw_oracle_h/{c}.npz", **z); m += 1
print(f"[v28] yaw oracle files: {m}")
EOF
python -u speed_agree.py --dirs ens:../feats/yaw_ens,audio1:../feats/yaw_seq_a,audio_ens:../feats/yaw_aens,fused1:../feats/yaw_fused,fused2:../feats/yaw_fused2 < /dev/null | grep -vE "fused\(ens"

echo "===== 1. held-out simulation: audio ensemble speed, sigma_v grid; yaw oracle ====="
for R in a05:yaw_mix2_h:0.05 a07:yaw_mix2_h:0.07 a10:yaw_mix2_h:0.10 orc:yaw_oracle_h:0.05; do
  N=${R%%:*}; REST=${R#*:}; Y=../feats/${REST%%:*}; V=${REST#*:}
  for T in 2025_hungarian 2025_canadian 2025_austrian; do
    python -u match.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --yaw_dir $Y --gain 1.0 --sigma 3 --sigma_v $V --cauchy_c 15 --workers 22 --ids ../feats/fs14_unknown.txt --restrict_tracks $T --out ../feats/fsE${N}_$T.csv --calib_out ../feats/fsE_calib_tmp.json > /dev/null < /dev/null
  done
  python -u heldout.py --mode eval --data_dir ../data --emb "../feats/emb_cpu_train_s*of4.npz" --ret_diag ../feats/ret_fs_val_diag.csv --share_thr $THR --tracks $H --preds ../feats/fsE${N}_2025_hungarian.csv,../feats/fsE${N}_2025_canadian.csv,../feats/fsE${N}_2025_austrian.csv --priors ../feats/priors_val.pkl --out ../feats/fsE${N}_cluster.csv < /dev/null > /dev/null
  echo "[grid] $N done"
done
python - << 'EOF'
import json, numpy as np, pandas as pd
w = pd.read_csv("../feats/w_ho.csv").set_index("clip_id").w; rows = []
for n in ["fsR15", "fsA0.05", "fsEa05", "fsEa07", "fsEa10", "fsEorc"]:
    sc = pd.read_csv(f"../feats/{n}_cluster_scores.csv").set_index("clip_id"); ww = w.reindex(sc.index).fillna(0).to_numpy(); ok = sc.track_ok.to_numpy(bool)
    rows.append(dict(run=n, score=sc.score.mean(), score_w=np.average(sc.score, weights=ww), track_acc=sc.track_ok.mean(),
                     start_gt100=((sc.e_start_m > 100) & ok).mean(), start_med=sc.e_start_m[ok].median(), span_med=sc.e_span_m[ok].median(),
                     s_span=sc.s_span[ok].mean(), s_path=sc.s_path[ok].mean()))
t = pd.DataFrame(rows)
print("\n==== held-out simulation: fsR15 flow speed | fsA0.05 audio model 1 | fsEa* audio ensemble (sigma_v) | fsEorc TRUE yaw + audio ens ====")
print(t.round(4).to_string(index=False))
b = t[t.run.isin(["fsEa05", "fsEa07", "fsEa10"])].sort_values("score_w").iloc[-1]
json.dump({"run": b.run, "sigma_v": {"fsEa05": 0.05, "fsEa07": 0.07, "fsEa10": 0.10}[b.run]}, open("../feats/v28_best.json", "w"))
print(f"[v28] best audio-ensemble run {b.run}; yaw oracle headroom {t[t.run=='fsEorc'].score_w.iloc[0] - b.score_w:+.4f} weighted")
EOF
N=$(python -c "import json; print(json.load(open('../feats/v28_best.json'))['run'])")
V=$(python -c "import json; print(json.load(open('../feats/v28_best.json'))['sigma_v'])")
P=../feats/${N}_2025_hungarian.csv,../feats/${N}_2025_canadian.csv,../feats/${N}_2025_austrian.csv
python -u heldout_bank.py --mode eval --data_dir ../data --priors ../feats/priors_val.pkl --emb "../feats/emb_cpu_train_s*of4.npz" --yaw_dir ../feats/yaw_mix2_h --gain 1.0 --cluster_csv ../feats/${N}_cluster.csv --tracks $H --preds $P --ratio 2 --inl_s 0.5 --out ../feats/fsE_bank.csv < /dev/null | grep -E "best:" || true

echo "===== 2. test -> sub_v28 ====="
for T in 2025_dutch 2025_miami 2025_são_paulo; do
  python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --yaw_dir ../feats/yaw_mix2 --gain 1.0 --sigma 3 --sigma_v $V --cauchy_c 15 --workers 22 --ids ../feats/ho_v15_test_unknown.txt --restrict_tracks $T --out ../feats/ho_v28test_$T.csv < /dev/null | tail -1
done
TP=../feats/ho_v28test_2025_dutch.csv,../feats/ho_v28test_2025_miami.csv,../feats/ho_v28test_2025_são_paulo.csv
python -u heldout.py --mode test --data_dir ../data --emb "../feats/emb_cpu_validation_s*of3.npz" --ret_diag ../subs/sub_retrieval_cpu_v3_diag.csv --share_thr $THR --tracks $TT --preds $TP --out ../subs/sub_heldout_cluster_v28.csv < /dev/null | grep -E "assignment|agrees" || true
python -u heldout_bank.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/yaw_mix2 --gain 1.0 --cluster_csv ../subs/sub_heldout_cluster_v28.csv --tracks $TT --preds $TP --config ../feats/fsE_bank_best.json --out ../subs/sub_heldout_bank_v28.csv < /dev/null | grep -E "changed" || true
python - << 'EOF'
import pandas as pd
seen = pd.read_csv("../subs/ret_ftall_test.csv", encoding="utf-8").set_index("clip_id")
ho = pd.read_csv("../subs/sub_heldout_bank_v28.csv", encoding="utf-8").set_index("clip_id")
out = seen.copy(); out.loc[ho.index, ho.columns] = ho.values
out.reset_index().to_csv("../subs/tmp_v28.csv", index=False, encoding="utf-8")
EOF
python -u speed_span.py --mode test --priors ../feats/priors_full.pkl --pred ../subs/tmp_v28.csv --yaw_dir ../feats/yaw_fused2 --seen_cfg ../feats/ss_w0.5.json --heldout_cfg ../feats/ss_off.json --heldout_csv ../subs/sub_heldout_bank_v28.csv --out ../subs/sub_v28.csv < /dev/null | tail -1
echo "[v28] done"
EOP
