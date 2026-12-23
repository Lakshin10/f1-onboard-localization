# sourced inside the container: chain_test <yaw dir name, e.g. yaw_stcm> <bank config json> <align config json> <out rows csv> <tag>
chain_test(){ Y=$1; BC=$2; AC=$3; OUT=$4; TG=$5
  THR=$(python -c "import json; print(json.load(open('../feats/ret_cpu3_val_thr.json'))['share'])")
  TT=2025_dutch,2025_miami,2025_são_paulo
  for T in 2025_dutch 2025_miami 2025_são_paulo; do
    python -u match.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --yaw_dir ../feats/$Y --gain 1.0 --sigma 3 --sigma_v 0.05 --cauchy_c 15 --alpha_sim 0.50,1.40,46 --workers 22 --ids ../feats/ho_v15_test_unknown.txt --restrict_tracks $T --out ../feats/ho_${TG}test_$T.csv < /dev/null | tail -1
  done
  TP=../feats/ho_${TG}test_2025_dutch.csv,../feats/ho_${TG}test_2025_miami.csv,../feats/ho_${TG}test_2025_são_paulo.csv
  python -u heldout.py --mode test --data_dir ../data --emb "../feats/emb_cpu_validation_s*of3.npz" --ret_diag ../subs/sub_retrieval_cpu_v3_diag.csv --share_thr $THR --tracks $TT --preds $TP --out ../subs/sub_heldout_cluster_${TG}.csv < /dev/null | grep -E "assignment|agrees" || true
  python -u heldout_bank.py --mode test --data_dir ../data --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/$Y --gain 1.0 --cluster_csv ../subs/sub_heldout_cluster_${TG}.csv --tracks $TT --preds $TP --config $BC --out ../subs/sub_heldout_bank_${TG}.csv < /dev/null | grep -E "changed" || true
  python - ${TG} << 'EOF'
import sys, pandas as pd
tg = sys.argv[1]
keep = pd.read_csv("../subs/sub_heldout_bank_v33b.csv", encoding="utf-8").clip_id
b = pd.read_csv(f"../subs/sub_heldout_bank_{tg}.csv", encoding="utf-8").set_index("clip_id").reindex(keep)
cur = pd.read_csv("../subs/sub_heldout_v53.csv", encoding="utf-8").set_index("clip_id").reindex(keep)
print(f"[{tg}] test base: {len(b)} clips; circuit agrees with v53 for {(b.track == cur.track).mean()*100:.1f}%; missing {b.track.isna().sum()}")
b.reset_index().to_csv(f"../subs/ho_base_{tg}.csv", index=False, encoding="utf-8")
EOF
  python -u bank_align.py --mode test --priors ../feats/priors_full.pkl --emb "../feats/emb_cpu_validation_s*of3.npz" --yaw_dir ../feats/$Y --base ../subs/ho_base_${TG}.csv --tracks $TT --config $AC --out $OUT < /dev/null | grep --line-buffered -vE "^\[align\] cfg"
}
final_from(){ python - "$1" "$2" << 'EOF'
import sys, pandas as pd
s = pd.read_csv("../subs/final_v43_v53.csv", encoding="utf-8").set_index("clip_id")
h = pd.read_csv(sys.argv[1], encoding="utf-8").set_index("clip_id")
old = s.reindex(h.index).copy(); s.loc[h.index, h.columns] = h.values
s.reset_index().to_csv(sys.argv[2], index=False, encoding="utf-8")
print(f"[final] {sys.argv[2]}: final_v43_v53 with {len(h)} unseen rows replaced; circuit changed {(old.track != h.track).sum()}, start moved > 0.005 lap {(abs(old.fraction_start - h.fraction_start) > 0.005).sum()}")
EOF
}
