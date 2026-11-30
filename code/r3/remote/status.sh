#!/bin/bash
# Progress of the held-out jobs (read-only).
R=$REMOTE_ROOT
echo "$(date '+%H:%M') bench=$(ls $R/results/heldout/bench | grep -c 'json.done')/36 live=$(ls $R/results/heldout/live | grep -c DONE)/12 r18=$(ls $R/results/heldout/tables | grep r18m | grep -c 'npz$')/6"
for f in $R/logs/ho_live_*_700[123].log; do n=$(grep -c 'done;' $f); [ -n "$(pgrep -f "bench_live.py $(basename $f .log | cut -d_ -f3) mixed $(basename $f .log | cut -d_ -f4) $(basename $f .log | cut -d_ -f5) ")" ] && r=RUN || r=---; echo "  $(basename $f .log) $r units=$n/10 $(tail -n1 $f | grep -o 'elapsed [0-9]*s')"; done
