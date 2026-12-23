#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_probe
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# (1) audio probe on 10 random training + 3 test clips; (2) straights vs corners breakdown
/scratch/ln2614/f1/ctr.sh << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
echo "decoders: ffmpeg=$(which ffmpeg) ffprobe=$(which ffprobe)"; python -c "import av; print('PyAV', av.__version__)" 2>/dev/null || echo "no PyAV"
python -u audio_probe.py --data_dir ../data --n 10 --n_test 3
python -u straights_check.py --priors ../feats/priors_full.pkl --scores seen_frozen_random:../feats/ret_joint_val_scores.csv,seen_finetuned_grouped:../feats/ret_grp_ft_val_scores.csv,heldout_fullsim:../feats/fsR15_cluster_scores.csv
echo "[probe] done"
EOP
