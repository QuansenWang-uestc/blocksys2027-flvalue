#!/bin/bash
# Watchdog: two job queues may start the same Group C item. If more than one bench_live.py process with identical
# arguments exists, kill the youngest (it has not written anything; outputs are written only at the end of a run).
R=$REMOTE_ROOT
while true; do
  ps -u $(whoami) -o pid=,etimes=,args= | grep '[r]3/bench_live.py' | awk '{a=""; for(i=4;i<=NF;i++) a=a" "$i; print $1, $2, a}' | sort -k3 > $R/logs/.dedup.tmp 2>/dev/null || true
  awk '{k=""; for(i=3;i<=NF;i++) k=k" "$i; if (k in seen) { if ($2 < age[k]) print $1; else print pid[k]; } else {seen[k]=1; age[k]=$2; pid[k]=$1} }' $R/logs/.dedup.tmp | while read p; do
    echo "$(date '+%F %T') duplicate run, killing youngest PID $p: $(ps -o args= -p $p | cut -c1-120)"; kill $p; done
  rm -f $R/logs/.dedup.tmp; sleep 30
done
