#!/bin/bash
# Re-run Group C items whose first attempt crashed with CUDA OOM (other jobs on the shared GPU) before writing any
# output. Items run one at a time; an item with a .DONE marker is never run again. Args: GPU, item list (ds_n_seed).
R=$REMOTE_ROOT; G=$1
for a in $2; do set -- $(echo $a | tr _ ' ')
  for att in 2 3 4; do
    ls $R/results/heldout/live/live_$1_mixed_n$2_s$3_E1_*.json.DONE >/dev/null 2>&1 && break
    cp $R/logs/ho_live_$a.log $R/logs/ho_live_${a}_crash$((att-1)).log 2>/dev/null
    echo "$(date '+%F %T') $a attempt $att on GPU $G"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True bash $R/code/r3/remote/heldout_C.sh $G "$a"; sleep 20
  done
done
