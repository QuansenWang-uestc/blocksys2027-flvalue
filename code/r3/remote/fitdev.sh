#!/bin/bash
export HF_HOME=$REMOTE_BASE/hf PIP_CACHE_DIR=$REMOTE_BASE/pipcache XDG_CACHE_HOME=$REMOTE_BASE/xdg TMPDIR=$REMOTE_BASE/tmp TORCH_HOME=$REMOTE_BASE/torch MPLCONFIGDIR=$REMOTE_BASE/xdg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $REMOTE_ROOT/code
for f in $REMOTE_ROOT/results/r3dev/lg_fmnist_mixed_s10[01]_*.npz $REMOTE_ROOT/results/r3dev/lgK_*_s100_*.npz; do
  b=$(basename $f .npz); CUDA_VISIBLE_DEVICES= nice -n 10 $REMOTE_BASE/venv_gpu/bin/python r3/bench10_fit.py $f $REMOTE_ROOT/results/r3dev/bench/fit_$b.json > $REMOTE_ROOT/logs/fit_$b.log 2>&1 &
done
for a in "50 0" "50 1" "100 0"; do
  CUDA_VISIBLE_DEVICES=3 DEVICE=cuda FITDEV=1 REF_PAIRS=4000 REPS=5 TS=2000 ONLY=calm,calm_pairs,calm_strat,calm_loopairs $REMOTE_BASE/venv_gpu/bin/python r3/bench_live.py fmnist mixed $a $REMOTE_ROOT/results/r3dev/live_fit > $REMOTE_ROOT/logs/fitlive_${a// /_}.log 2>&1 &
done
wait
