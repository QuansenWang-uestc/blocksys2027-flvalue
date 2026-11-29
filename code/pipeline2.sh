#!/usr/bin/env bash
# Starts scalability runs as soon as recording shards free a thread; then runs offline estimators in one process.
cd /home/zyc/auto/research/2026-11-19_blocksys27_flvalue/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
PY=/home/zyc/auto/research/2026-11-05_baseline_audit/baseline_reproduction/.venv/bin/python
s100=0; s50=0
while true; do
  nrec=$(pgrep -f "run_record.py test" | wc -l)
  if [ $nrec -le 2 ] && [ $s100 -eq 0 ]; then nice -n 10 $PY run_scal.py 100 0 > logs/scal_100.log 2>&1 & s100=1; echo "$(date +%T) start scal100"; fi
  if [ $nrec -le 1 ] && [ $s50 -eq 0 ]; then nice -n 10 $PY run_scal.py 50 0 > logs/scal_50.log 2>&1 & s50=1; echo "$(date +%T) start scal50"; fi
  if [ $nrec -eq 0 ]; then break; fi
  sleep 20
done
echo "$(date +%T) recordings done"
games=$(ls ../results/games/*.npz | grep -v "_s10[01]_")
nice -n 10 $PY run_offline.py $games > logs/off_test_0.log 2>&1
echo "$(date +%T) offline done"
wait
echo "$(date +%T) scal done"
