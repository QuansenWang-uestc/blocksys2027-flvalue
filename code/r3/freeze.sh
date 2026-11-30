#!/bin/bash
# Record hashes of the R3 pre-specification and the frozen code; make the pre-specification read-only.
cd "$(dirname "$0")/../.."
{
  echo "# R3 pre-specification + frozen code, recorded $(date '+%Y-%m-%dT%H:%M:%S%z') before any held-out estimator run"
  sha256sum experiments/prespec_r3.md code/flv/cv2.py code/flv/estimators.py code/flv/games.py code/flv/fl.py code/flv/data.py \
    code/flv/models.py code/configs.py code/r3/bench10.py code/r3/bench_live.py code/r3/rec_logits_gpu.py code/r3/an_confirm.py \
    code/r3/remote/heldout_A_rec.sh code/r3/remote/heldout_A_bench.sh code/r3/remote/heldout_B_rec.sh code/r3/remote/heldout_C.sh \
    data/svhn_hf/train.parquet data/svhn_hf/test.parquet
} >> logs/prereg_hash.txt
chmod a-w experiments/prespec_r3.md
tail -20 logs/prereg_hash.txt
