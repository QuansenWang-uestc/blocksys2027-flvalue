#!/bin/bash
# Like rerun_C_oom.sh, but each attempt picks the GPU with the most free memory (needs >= 8 GB free; else waits).
# Only items without a .DONE marker are run; crashed attempts (CUDA OOM from other users' jobs) leave no output.
R=$REMOTE_ROOT
for a in $1; do set -- $(echo $a | tr _ ' ')
  for att in 2 3 4 5 6 7; do
    ls $R/results/heldout/live/live_$1_mixed_n$2_s$3_E1_*.json.DONE >/dev/null 2>&1 && break
    while true; do G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1)
      [ "${G#*, }" -ge 8000 ] && break; sleep 60; done
    G=${G%%,*}
    [ -e $R/logs/ho_live_$a.log ] && cp $R/logs/ho_live_$a.log $R/logs/ho_live_${a}_crash$((att-1)).log
    echo "$(date '+%F %T') $a attempt $att on GPU $G"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True bash $R/code/r3/remote/heldout_C.sh $G "$a"; sleep 30
  done
done
