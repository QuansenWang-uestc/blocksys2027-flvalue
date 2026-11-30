#!/bin/bash
# Launch the held-out confirmation jobs once (refuses to run twice). Args: GPU for group C stream 1, GPU for stream 2.
R=$REMOTE_ROOT; M=$R/results/heldout/LAUNCHED.done
[ -e $M ] && { echo "already launched"; exit 1; }
mkdir -p $R/results/heldout; date > $M
G1=${1:-6}; G2=${2:-4}
# Group C (live, n=50 then n=100), two streams of three concurrent federations
tmux new-session -d -s ccp_B3_hoC1 "bash $R/code/r3/remote/heldout_C.sh $G1 'fmnist_50_7001 fmnist_50_7002 fmnist_50_7003'; bash $R/code/r3/remote/heldout_C.sh $G1 'fmnist_100_7001 fmnist_100_7002 fmnist_100_7003'"
tmux new-session -d -s ccp_B3_hoC2 "bash $R/code/r3/remote/heldout_C.sh $G2 'svhn_50_7001 svhn_50_7002 svhn_50_7003'; bash $R/code/r3/remote/heldout_C.sh $G2 'svhn_100_7001 svhn_100_7002 svhn_100_7003'"
# Group A/B benchmarks on the recorded tables (CPU), at most 5 concurrent processes; B tables are picked up when they appear
tmux new-session -d -s ccp_B3_hoBench "bash $R/code/r3/remote/heldout_A_bench.sh 5 > $R/logs/hoA_bench.log 2>&1"
tmux ls | grep ccp_B3_ho
