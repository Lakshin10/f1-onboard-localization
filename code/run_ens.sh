#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_ens
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Ensemble of the sequence models: yaw_ens (validation + test clips) and yaw_ens_h (all clips of
# the 3 sim held-out circuits, for the full-circuit simulation).
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
python -u ens_yaw.py --dirs ../feats/yaw_seq,../feats/yaw_seq_s1,../feats/yaw_seq_s2 --out_dir ../feats/yaw_ens --min_models 2
python -u ens_yaw.py --dirs ../feats/yaw_seq_h,../feats/yaw_seq_s1,../feats/yaw_seq_s2 --out_dir ../feats/yaw_ens_h --min_models 2
python - << 'EOF'
# heading / distance error of the ensemble vs each member on the validation clips
import glob, os, numpy as np, pandas as pd, unicodedata
nfc = lambda x: unicodedata.normalize("NFC", x)
tr = pd.read_csv("../data/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc)
c2t = dict(zip(tr.clip_id, tr.track)); H = {"2025_hungarian", "2025_canadian", "2025_austrian"}
val = [l.strip() for l in open("../data/val_ids.txt") if l.strip()]
tel = pd.read_csv("../data/train_telemetry.csv", usecols=["clip_id", "t_s", "heading_deg", "speed_mps"])
tel = tel[tel.clip_id.isin(set(val))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
rows = []
for d in ["yaw_seq", "yaw_seq_s1", "yaw_seq_s2", "yaw_ens"]:
    for c in val:
        f = f"../feats/{d}/{c}.npz"
        if not os.path.exists(f) or c not in tel.groups: continue
        z = np.load(f); g = tel.get_group(c); t = z["t"][: len(z["yaw"]) + 1]
        h = np.interp(t, g.t_s, g.heading_deg); h = h - h[0]
        hp = np.concatenate([[0], np.cumsum(z["yaw"])])
        mid = 0.5 * (t[1:] + t[:-1]); v = np.interp(mid, g.t_s, g.speed_mps)
        D = (v * np.diff(t)).sum(); Dp = (z["speed"] * np.diff(t)).sum()
        rows.append(dict(model=d, ho=c2t[c] in H, head_rms=np.sqrt(np.mean((hp - h) ** 2)), dist_rel=abs(Dp - D) / max(D, 1)))
r = pd.DataFrame(rows)
print(r.groupby(["model", "ho"]).agg(n=("head_rms", "size"), head_rms_med=("head_rms", "median"),
      head_rms_p90=("head_rms", lambda x: x.quantile(.9)), dist_rel_med=("dist_rel", "median")).round(3).to_string())
EOF
echo "[ens] done"
EOP
