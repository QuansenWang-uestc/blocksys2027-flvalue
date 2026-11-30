#!/bin/bash
# Group A recordings (n=10 coalition-logit tables), held-out seeds; GPU $1
export HF_HOME=$REMOTE_BASE/hf PIP_CACHE_DIR=$REMOTE_BASE/pipcache XDG_CACHE_HOME=$REMOTE_BASE/xdg TMPDIR=$REMOTE_BASE/tmp TORCH_HOME=$REMOTE_BASE/torch MPLCONFIGDIR=$REMOTE_BASE/xdg OMP_NUM_THREADS=2
cd $REMOTE_ROOT/code; O=$REMOTE_ROOT/results/heldout/tables; mkdir -p $O
for ds in $2; do for sc in mixed noniid; do for s in 7001 7002 7003; do
  CUDA_VISIBLE_DEVICES=$1 FL_DEVICE=cuda LOCAL_E=1 ROUNDS=0,4,8,12,16 CHUNK=64 $REMOTE_BASE/venv_gpu/bin/python r3/rec_logits_gpu.py $ds $sc $s $O
done; done; done
