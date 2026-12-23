#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_aspd
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# (1) straights vs corners (the part that never ran: ffmpeg was eating the rest of the script
#     from stdin -- fixed with stdin=DEVNULL); (2) absolute speed from audio by gear-line snapping
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
echo "===== straights vs corners ====="
python -u straights_check.py --priors ../feats/priors_full.pkl --scores seen_frozen_random:../feats/ret_joint_val_scores.csv,seen_finetuned_grouped:../feats/ret_grp_ft_val_scores.csv,heldout_fullsim:../feats/fsR15_cluster_scores.csv < /dev/null
echo "===== audio: gear-line speed ====="
python -u audio_speed.py --data_dir ../data --flow_dir ../feats/yaw_seq_g1 --eval_ids ../data/val_grp_ids.txt < /dev/null
echo "[aspd] done"
EOP
