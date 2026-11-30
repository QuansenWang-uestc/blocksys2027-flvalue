#!/bin/bash
# Supervisor for the remaining Group C items on a crowded shared server. Every 60 s: for each item without a .DONE
# marker and without a running bench_live process, start it on the GPU with the lowest utilisation among those with
# enough free memory (fmnist >= 6 GB, svhn >= 11 GB) and at most 2 of our live jobs; at most MAXLIVE (6) live jobs in total. Crashed attempts (CUDA OOM caused by
# other users' jobs) leave no output and are retried (max 6 attempts per item). Item = ds_n_seed.
R=$REMOTE_ROOT; ITEMS="$1"; declare -A ATT
while true; do
  left=0
  for a in $ITEMS; do set -- $(echo $a | tr _ ' ')
    ls $R/results/heldout/live/live_$1_mixed_n$2_s$3_E1_*.json.DONE >/dev/null 2>&1 && continue
    left=$((left+1))
    pgrep -f "bench_live.py $1 mixed $2 $3 " >/dev/null && continue
    [ "${ATT[$a]:-0}" -ge 6 ] && continue
    [ "$(pgrep -f 'bench_live.py' | wc -l)" -ge "${MAXLIVE:-6}" ] && continue   # CPU quota: <= 6 live jobs (1 core each)
    need=6000; [ "$1" = svhn ] && need=11000
    G=""
    while IFS=, read idx free util; do
      ours=0; for p in $(pgrep -f "bench_live.py"); do nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | grep -q "^$p, $(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i=$idx '$1==i{print $2}')" && ours=$((ours+1)); done
      [ "$free" -ge "$need" ] && [ "$ours" -lt 2 ] && { G=$idx; break; }
    done < <(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ' ' | sort -t, -k3 -n)
    [ -z "$G" ] && continue
    ATT[$a]=$(( ${ATT[$a]:-0} + 1 ))
    [ -e $R/logs/ho_live_$a.log ] && cp $R/logs/ho_live_$a.log $R/logs/ho_live_${a}_crash_s${ATT[$a]}.log
    echo "$(date '+%F %T') start $a attempt ${ATT[$a]} on GPU $G"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid bash $R/code/r3/remote/heldout_C.sh $G "$a" > /dev/null 2>&1 &
    sleep 90
  done
  [ $left -eq 0 ] && { echo "$(date '+%F %T') all done"; break; }
  sleep 60
done
