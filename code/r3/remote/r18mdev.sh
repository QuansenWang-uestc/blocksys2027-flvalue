#!/bin/bash
export HF_HOME=$REMOTE_BASE/hf PIP_CACHE_DIR=$REMOTE_BASE/pipcache XDG_CACHE_HOME=$REMOTE_BASE/xdg TMPDIR=$REMOTE_BASE/tmp TORCH_HOME=$REMOTE_BASE/torch MPLCONFIGDIR=$REMOTE_BASE/xdg
cd $REMOTE_ROOT/code
until ls $REMOTE_ROOT/results/r3dev/lgK_cifar10_r18_mixed_s100_*.npz >/dev/null 2>&1; do sleep 10; done
tmux kill-session -t ccp_B3_r18dev
for a in "mixed 100" "noniid 100"; do
  CUDA_VISIBLE_DEVICES=6 FL_DEVICE=cuda LOCAL_E=2 ROUNDS=24,29,34,39 CHUNK=8 $REMOTE_BASE/venv_gpu/bin/python r3/rec_logits_gpu.py cifar10_r18m $a $REMOTE_ROOT/results/r3dev
done
