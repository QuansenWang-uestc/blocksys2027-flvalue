#!/bin/bash
# Group C live runs: $1 = GPU, $2 = list of ds_n_seed
export HF_HOME=$REMOTE_BASE/hf PIP_CACHE_DIR=$REMOTE_BASE/pipcache XDG_CACHE_HOME=$REMOTE_BASE/xdg TMPDIR=$REMOTE_BASE/tmp TORCH_HOME=$REMOTE_BASE/torch MPLCONFIGDIR=$REMOTE_BASE/xdg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $REMOTE_ROOT/code; O=$REMOTE_ROOT/results/heldout/live; mkdir -p $O
for a in $2; do set -- $1 $(echo $a | tr _ ' ')
  CUDA_VISIBLE_DEVICES=$1 DEVICE=cuda REF_PAIRS=20000 REPS=5 TS=2000 $REMOTE_BASE/venv_gpu/bin/python r3/bench_live.py $2 mixed $3 $4 $O > $REMOTE_ROOT/logs/ho_live_$2_$3_$4.log 2>&1 &
done
wait
