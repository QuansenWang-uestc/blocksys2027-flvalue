#!/usr/bin/env bash
# Round 2: resumable launcher for the scalability runs (n = 50/100, FL seeds 0-2), identical frozen config of run_scal.py.
# Each job: 1 thread, nice 10, detached; run_scal.py skips a (n, seed) whose output already exists (atomic write + .DONE).
cd /home/zyc/auto/research/2026-11-19_blocksys27_flvalue/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
PY=/home/zyc/auto/research/2026-11-05_baseline_audit/baseline_reproduction/.venv/bin/python
for job in "$@"; do   # job = n:seed
  n=${job%%:*}; s=${job##*:}
  setsid nohup nice -n 10 $PY run_scal.py $n $s > logs/scal_${n}_s${s}.log 2>&1 < /dev/null &
  echo "launched n=$n seed=$s pid=$!"
done
