#!/bin/bash
export HF_HOME=$REMOTE_BASE/hf PIP_CACHE_DIR=$REMOTE_BASE/pipcache XDG_CACHE_HOME=$REMOTE_BASE/xdg TMPDIR=$REMOTE_BASE/tmp TORCH_HOME=$REMOTE_BASE/torch MPLCONFIGDIR=$REMOTE_BASE/xdg
cd $REMOTE_ROOT/code
for a in "mixed 100" "mixed 101" "noniid 100"; do
  CUDA_VISIBLE_DEVICES=6 FL_DEVICE=cuda LOCAL_E=2 ROUNDS=3,7,11,15,19 CHUNK=8 $REMOTE_BASE/venv_gpu/bin/python r3/rec_logits_gpu.py cifar10_r18 $a $REMOTE_ROOT/results/r3dev
done
