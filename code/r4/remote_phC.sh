#!/bin/bash
# POST-HOC group-C run on mus1: $1 = GPU, rest = items ds_n_seed (run sequentially on that GPU, 3 parallel lanes per GPU via caller)
export HF_HOME=$REMOTE_BASE/hf PIP_CACHE_DIR=$REMOTE_BASE/pipcache XDG_CACHE_HOME=$REMOTE_BASE/xdg TMPDIR=$REMOTE_BASE/tmp TORCH_HOME=$REMOTE_BASE/torch MPLCONFIGDIR=$REMOTE_BASE/xdg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
R=$REMOTE_ROOT; cd $R/code; O=$R/results/heldout/posthoc_r4_live2; mkdir -p $O $R/logs
G=$1; shift
for a in "$@"; do set -- $(echo $a | tr _ ' ')
  ref=$(ls $R/results/heldout/live/live_$1_mixed_n$2_s$3_E1_*.json | grep -v DONE | head -1)
  CUDA_VISIBLE_DEVICES=$G DEVICE=cuda REPS=5 TS=2000 BUDF=5 $REMOTE_BASE/venv_gpu/bin/python r4/bench_live_r4.py $1 mixed $2 $3 $O $ref > $R/logs/phC_$1_$2_$3.log 2>&1
done
