#!/bin/bash
export HF_HOME=$REMOTE_BASE/hf PIP_CACHE_DIR=$REMOTE_BASE/pipcache XDG_CACHE_HOME=$REMOTE_BASE/xdg TMPDIR=$REMOTE_BASE/tmp TORCH_HOME=$REMOTE_BASE/torch MPLCONFIGDIR=$REMOTE_BASE/xdg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $REMOTE_ROOT/code
CUDA_VISIBLE_DEVICES=3 DEVICE=cuda REF_PAIRS=4000 REPS=5 TS=2000 ONLY=calm,calm_nosel,cv_js $REMOTE_BASE/venv_gpu/bin/python r3/bench_live.py fmnist mixed 50 0 $REMOTE_ROOT/results/r3dev/live_sel > $REMOTE_ROOT/logs/devsel50.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 DEVICE=cuda REF_PAIRS=4000 REPS=5 TS=2000 ONLY=calm,calm_nosel,cv_js $REMOTE_BASE/venv_gpu/bin/python r3/bench_live.py fmnist mixed 100 0 $REMOTE_ROOT/results/r3dev/live_sel > $REMOTE_ROOT/logs/devsel100.log 2>&1 &
wait
