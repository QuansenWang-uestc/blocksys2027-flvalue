#!/bin/bash
# Extra worker for Group C items (to run them in parallel with the sequential queues). Skips items that have a .DONE
# marker or whose bench_live process is already running; picks the GPU with the most free memory (>= 10 GB).
# Retries an item after a crash (CUDA OOM caused by other users' jobs; crashed attempts leave no output).
R=$REMOTE_ROOT
for a in $1; do set -- $(echo $a | tr _ ' ')
  for att in 1 2 3 4 5; do
    ls $R/results/heldout/live/live_$1_mixed_n$2_s$3_E1_*.json.DONE >/dev/null 2>&1 && break
    pgrep -f "bench_live.py $1 mixed $2 $3 " >/dev/null && { echo "$(date '+%F %T') $a already running elsewhere, skip"; break; }
    while true; do G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1)
      [ "${G#*, }" -ge 10000 ] && break; sleep 60; done
    G=${G%%,*}
    [ -e $R/logs/ho_live_$a.log ] && cp $R/logs/ho_live_$a.log $R/logs/ho_live_${a}_crash_g$att.log
    echo "$(date '+%F %T') $a attempt $att on GPU $G"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True bash $R/code/r3/remote/heldout_C.sh $G "$a"; sleep 30
  done
done
