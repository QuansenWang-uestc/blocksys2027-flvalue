#!/bin/bash
# Group A/B benchmarks: one CPU process per table, at most $1 at a time; skips finished ones (.done)
cd $REMOTE_ROOT/code; I=$REMOTE_ROOT/results/heldout/tables; O=$REMOTE_ROOT/results/heldout/bench; mkdir -p $O
run() { f=$1; b=$(basename $f .npz); [ -e $O/$b.json.done ] && return; OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= REPS=10 nice -n 10 $REMOTE_BASE/venv_gpu/bin/python r3/bench10.py $f $O/$b.json > $REMOTE_ROOT/logs/ho_bench_$b.log 2>&1 && date > $O/$b.json.done; }
export -f run; export O P
while true; do
  for f in $I/lgK_*[0-9a-f].npz; do b=$(basename $f .npz); [ -e $O/$b.json.done ] || [ -e $O/$b.json.started ] || { touch $O/$b.json.started; while [ $(jobs -r | wc -l) -ge $1 ]; do sleep 5; done; run $f & }; done
  n_tab=$(ls $I/lgK_*[0-9a-f].npz 2>/dev/null | wc -l); n_done=$(ls $O/*.done 2>/dev/null | wc -l)
  [ "$n_tab" -ge 36 ] && [ "$n_done" -ge 36 ] && break; sleep 30
done
