#!/bin/bash
# Remaining Group B table recordings (design independent). Each item is retried (max 4 attempts) if it crashes
# (CUDA OOM caused by other jobs on the shared GPU); a crashed attempt leaves no output. Args: GPU, item list.
R=$REMOTE_ROOT; G=$1
for a in $2; do sc=${a%_*}; s=${a#*_}
  for att in 1 2 3 4; do
    ls $R/results/heldout/tables/lgK_cifar10_r18m_${sc}_s${s}_E2_*[0-9a-f].npz >/dev/null 2>&1 && break
    echo "$(date '+%F %T') $a attempt $att"; PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_NUM_THREADS=2 CHUNK=2 bash $R/code/r3/remote/heldout_B_rec.sh $G "$a"; sleep 20
  done
done
