#!/usr/bin/env bash
# usage: launch.sh <logname> <nshard> <python args...>   (each shard: 1 thread, nice 10)
name=$1; ns=$2; shift 2
cd /home/zyc/auto/research/2026-11-19_blocksys27_flvalue/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1 PYTHONPATH=/home/zyc/auto/research/2026-11-19_blocksys27_flvalue/code/.pydeps
for ((k=0;k<ns;k++)); do
  SHARD=$k NSHARD=$ns setsid nohup nice -n 10 /home/zyc/auto/research/2026-11-05_baseline_audit/baseline_reproduction/.venv/bin/python "$@" > logs/${name}_$k.log 2>&1 < /dev/null &
done
echo launched $name x$ns
