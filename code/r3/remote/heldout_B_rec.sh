#!/bin/bash
export HF_HOME=$REMOTE_BASE/hf PIP_CACHE_DIR=$REMOTE_BASE/pipcache XDG_CACHE_HOME=$REMOTE_BASE/xdg TMPDIR=$REMOTE_BASE/tmp TORCH_HOME=$REMOTE_BASE/torch MPLCONFIGDIR=$REMOTE_BASE/xdg OMP_NUM_THREADS=2
cd $REMOTE_ROOT/code; O=$REMOTE_ROOT/results/heldout/tables; mkdir -p $O
for a in $2; do set -- $1 $(echo $a | tr _ ' '); 
  CUDA_VISIBLE_DEVICES=$1 FL_DEVICE=cuda LOCAL_E=2 ROUNDS=24,29,34,39 CHUNK=${CHUNK:-4} $REMOTE_BASE/venv_gpu/bin/python r3/rec_logits_gpu.py cifar10_r18m $2 $3 $O
done
