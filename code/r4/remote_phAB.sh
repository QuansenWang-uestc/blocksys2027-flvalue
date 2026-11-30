#!/bin/bash
# POST-HOC A/B overflow on mus1 (CPU only): runs bench_r4.py on the held-out tables listed in logs/phAB_queued.txt, 16 single-thread jobs.
# The CPU venv's torch fails to import on mus1 (libtorch_cuda ncclCommResume), so venv_gpu is used with CUDA_VISIBLE_DEVICES="".
export HF_HOME=$REMOTE_BASE/hf PIP_CACHE_DIR=$REMOTE_BASE/pipcache XDG_CACHE_HOME=$REMOTE_BASE/xdg TMPDIR=$REMOTE_BASE/tmp TORCH_HOME=$REMOTE_BASE/torch MPLCONFIGDIR=$REMOTE_BASE/xdg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
R=$REMOTE_ROOT; cd $R; mkdir -p results/heldout/posthoc_r4 logs/posthoc_r4
cat logs/phAB_queued.txt | xargs -P 16 -I{} sh -c '$REMOTE_BASE/venv_gpu/bin/python code/r4/bench_r4.py results/heldout/tables/{}.npz results/heldout/posthoc_r4/{}.json > logs/posthoc_r4/{}.log 2>&1 && touch results/heldout/posthoc_r4/{}.json.DONE'
