#!/bin/bash
cd $REMOTE_ROOT/code
for f in $REMOTE_ROOT/results/r3dev/lg_fmnist_mixed_s100_*.npz $REMOTE_ROOT/results/r3dev/lg_fmnist_mixed_s101_*.npz $REMOTE_ROOT/results/r3dev/lgK_fmnist_noniid_s100_*.npz $REMOTE_ROOT/results/r3dev/lgK_adult_mixed_s100_*.npz $REMOTE_ROOT/results/r3dev/lgK_adult_noniid_s100_*.npz $REMOTE_ROOT/results/r3dev/lgK_cifar10_mixed_s100_*.npz $REMOTE_ROOT/results/r3dev/lgK_mnist_mixed_s100_*.npz; do
  b=$(basename $f .npz)
  OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= nice -n 10 $REMOTE_BASE/venv_gpu/bin/python r3/bench10_calm.py $f $REMOTE_ROOT/results/r3dev/bench/sel_$b.json > $REMOTE_ROOT/logs/sel_$b.log 2>&1 &
done
wait
