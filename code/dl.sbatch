#!/bin/bash
#SBATCH --job-name=f1_dl
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/ln2614/f1/logs/%x_%j.out
cd /scratch/ln2614/f1/data
( while sleep 300; do echo "$(date +%T)  on disk: $(du -sh /scratch/ln2614/f1/data | cut -f1)  val mp4: $(find . -name '*.mp4' -path '*valid*' | wc -l)  train mp4: $(find . -name '*.mp4' -path '*train*' | wc -l)"; done ) &
for part in validation train; do
  echo "=== $part: download start $(date +%T)"
  /scratch/ln2614/f1/ctr.sh << EOP
source /ext3/env.sh
export PYTHONPATH=/scratch/ln2614/f1/pylibs:\$PYTHONPATH
cd /scratch/ln2614/f1/data
python -u -c "from huggingface_hub import hf_hub_download; hf_hub_download('pxndey/csgy6643-p5', '$part.tar', repo_type='dataset', local_dir='.')"
EOP
  echo "=== $part: downloaded $(date +%T), first members:"
  tar -tf $part.tar | head -3
  tar -xf $part.tar && rm -f $part.tar
  echo "=== $part: extracted $(date +%T)"
done
echo "validation mp4: $(find . -name '*.mp4' -path '*valid*' | wc -l)   train mp4: $(find . -name '*.mp4' -path '*train*' | wc -l)"
kill %1
