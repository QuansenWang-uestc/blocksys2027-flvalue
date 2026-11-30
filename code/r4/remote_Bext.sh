#!/bin/bash
# POST-HOC extension of group B (ResNet-18 on CIFAR-10) with new seeds: record the coalition-logit table (GPU), then run the
# confirmatory benchmark code (code/r3/bench10.py, REPS=10) on it (CPU). Args: GPU, item (scenario_seed).
R=$REMOTE_ROOT; G=$1; a=$2; sc=${a%_*}; s=${a#*_}
export HF_HOME=$REMOTE_BASE/hf PIP_CACHE_DIR=$REMOTE_BASE/pipcache XDG_CACHE_HOME=$REMOTE_BASE/xdg TMPDIR=$REMOTE_BASE/tmp TORCH_HOME=$REMOTE_BASE/torch MPLCONFIGDIR=$REMOTE_BASE/xdg OMP_NUM_THREADS=2 TORCH_NUM_THREADS=2
T=$R/results/posthoc_r5/Bext_tables; O=$R/results/posthoc_r5/Bext_bench; mkdir -p $T $O $TMPDIR
cd $R/code
for att in 1 2 3 4 5; do
  ls $T/lgK_cifar10_r18m_${sc}_s${s}_E2_*[0-9a-f].npz >/dev/null 2>&1 && break
  echo "$(date '+%F %T') $a attempt $att"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G FL_DEVICE=cuda LOCAL_E=2 ROUNDS=24,29,34,39 CHUNK=2 \
    $REMOTE_BASE/venv_gpu/bin/python r3/rec_logits_gpu.py cifar10_r18m $sc $s $T; sleep 20
done
f=$(ls $T/lgK_cifar10_r18m_${sc}_s${s}_E2_*[0-9a-f].npz); b=$(basename $f .npz)
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= REPS=10 nice -n 10 $REMOTE_BASE/venv_gpu/bin/python r3/bench10.py $f $O/$b.json && date > $O/$b.json.done
echo "$(date '+%F %T') $a DONE"
