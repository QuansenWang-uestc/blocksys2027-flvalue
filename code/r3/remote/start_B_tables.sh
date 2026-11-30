#!/bin/bash
# Group B held-out table recordings (design independent: FL simulation + all 2^10 coalition logits; no estimator). GPU $1
R=$REMOTE_ROOT; G=${1:-6}
for i in 1 2 3; do L=("" "mixed_7001 noniid_7001" "mixed_7002 noniid_7002" "mixed_7003 noniid_7003")
  tmux new-session -d -s ccp_B3_hoB$i "TORCH_NUM_THREADS=2 bash $R/code/r3/remote/heldout_B_rec.sh $G '${L[$i]}' > $R/logs/hoB_rec$i.log 2>&1"
done
tmux ls | grep ccp_B3_hoB
