#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_v48
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# v48 (A100): UNSEEN descriptor adapted with PSEUDO LABELS. The fine-tuned place descriptor is trained further with the
#  aligned unseen clips as extra labelled places (position = aligned start + kappa * learned distance), then the unseen
#  alignment is re-run with it.
#  sim : init ft_best.pt (grouped model, never saw Hungary/Canada/Austria labels) + pseudo labels of those 3 circuits
#        from the v39 simulation rows (fsP_align.csv) -> emb_ftps_sim_train.npz -> bank_align grid (w 20/80/320 x
#        span blend 0/0.5) -> fsS_ftps_align_best.json   (compare with v44's cpu / ft rows)
#  test: init ftall_best.pt + pseudo labels of the unseen test clips from sub_heldout_align_v39.csv
#        -> emb_ftps_test_validation.npz -> bank_align test with the sim best -> sub_heldout_v48.csv
/scratch/ln2614/f1/ctr_gpu.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
H=2025_hungarian,2025_canadian,2025_austrian
TT=2025_dutch,2025_miami,2025_são_paulo
for CK in ../feats/ft_best.pt ../feats/ftall_best.pt; do [ -f $CK ] || echo "[v48] WARNING: $CK missing -> training from the DINOv2 weights"; done
I1=""; [ -f ../feats/ft_best.pt ] && I1="--init ../feats/ft_best.pt"
I2=""; [ -f ../feats/ftall_best.pt ] && I2="--init ../feats/ftall_best.pt"
echo "===== 1. sim fine-tune with pseudo labels ====="
python -u finetune_dino.py --data_dir ../data --priors ../feats/priors_val.pkl --val_ids ../data/val_grp_ids.txt --exclude_tracks $H --pseudo ../feats/fsP_align.csv --pseudo_yaw ../feats/yaw_mix3_h --pseudo_boost 3 $I1 --keep_last --steps 3000 --eval_every 3000 --lr_bb 5e-6 --workers 10 --tag ftps_sim < /dev/null | grep --line-buffered -vE "step [0-9]*[1-9]50/|step [0-9]*[1-9]00/" 
echo "===== 2. sim alignment with the adapted descriptor ====="
OMP_NUM_THREADS=1 python -u bank_align.py --mode eval --priors ../feats/priors_val.pkl --emb ../feats/emb_ftps_sim_train.npz --yaw_dir ../feats/yaw_mix3_h --base ../feats/fsM_bank.csv --tracks $H --w_apps 20,80,320 --deltas 5 --admit 0.3,0.5,0.7,0.9,1.0,1.0 --blends 0,0.5 --pblends 0 --min_round 4 --ref w20_d5_r6_align_b0 --workers 3 --out ../feats/fsS_ftps_align.csv < /dev/null | grep --line-buffered -vE "^\[align\] cfg|^\[align\] 2025"
echo "===== 3. test fine-tune with pseudo labels ====="
python -u finetune_dino.py --data_dir ../data --priors ../feats/priors_full.pkl --val_ids ../data/val_ids.txt --exclude_tracks "" --pseudo ../subs/sub_heldout_align_v39.csv --pseudo_yaw ../feats/yaw_mix3 --pseudo_frames "../feats/frames/validation_s*.npz" --pseudo_boost 3 $I2 --keep_last --steps 3000 --eval_every 3000 --lr_bb 5e-6 --workers 10 --tag ftps_test < /dev/null | grep --line-buffered -vE "step [0-9]*[1-9]50/|step [0-9]*[1-9]00/"
echo "===== 4. test alignment -> sub_heldout_v48.csv ====="
OMP_NUM_THREADS=1 python -u bank_align.py --mode test --priors ../feats/priors_full.pkl --emb ../feats/emb_ftps_test_validation.npz --yaw_dir ../feats/yaw_mix3 --base ../subs/ho_base_v38.csv --tracks $TT --config ../feats/fsS_ftps_align_best.json --out ../subs/sub_heldout_v48.csv < /dev/null | grep --line-buffered -vE "^\[align\] cfg"
echo "[v48] done"
EOP
