#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=f1_afeat
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
# Audio features (harmonic salience + band energies, 40 ms steps) for one split. Env: SPLIT
{ echo "export SPLIT=${SPLIT:-train}"; cat << 'EOP'
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:$PYTHONPATH
cd /scratch/ln2614/f1/code
python -u audio_feats.py --data_dir ../data --split $SPLIT --out_dir ../feats/audiofeat/$SPLIT --workers 22 < /dev/null
EOP
} | /scratch/ln2614/f1/ctr.sh
