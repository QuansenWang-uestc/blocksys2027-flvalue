#!/usr/bin/env bash
# Waits for the test recordings, then runs offline estimators (3 shards), then scalability (n=50, n=100) in parallel.
cd /home/zyc/auto/research/2026-11-19_blocksys27_flvalue/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
PY=/home/zyc/auto/research/2026-11-05_baseline_audit/baseline_reproduction/.venv/bin/python
while pgrep -f "run_record.py test" > /dev/null; do sleep 20; done
echo "$(date +%T) recordings done"
games=$(ls ../results/games/*.npz | grep -v "_s10[01]_")
for k in 0 1 2; do SHARD=$k NSHARD=3 nice -n 10 $PY run_offline.py $games > logs/off_test_$k.log 2>&1 & done
wait
echo "$(date +%T) offline done"
nice -n 10 $PY run_scal.py 50 0 > logs/scal_50.log 2>&1 &
nice -n 10 $PY run_scal.py 100 0 > logs/scal_100.log 2>&1 &
wait
echo "$(date +%T) scal done"
