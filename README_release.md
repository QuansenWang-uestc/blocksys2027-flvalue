# CALM: release archive (code, protocol, result files)

Companion archive of the paper "Curvature-Aware Shapley Valuation of Federated Clients with Auditable On-Chain
Settlement" (BlockSys 2027 submission). It contains the supplementary LaTeX source, all code, the pre-specified
protocol of the held-out test with its hash, and the result files that every reported number is computed from.

## Layout
- `supplementary/supplement.tex`: supplementary material (derivations, held-out protocol, all tables, contract details,
  development history).
- `code/flv/`: federated simulation (`fl.py`, `data.py`, `models.py` incl. ResNet-18 with GroupNorm), coalition games
  (`games.py`), baseline estimators (`estimators.py`: MC, TMC, GTG, KernelSHAP) and `cv2.py` (CALM, renormalized output
  averaging, OA control variates, CV with fitted coefficients, Owen sampling, regression-adjusted MC).
- `code/configs.py`: configurations (datasets, models, scenarios, learning rates).
- `code/r3/`: the pipeline of this paper.
  `rec_logits_gpu.py` simulates a federation and stores, for each valued round, the validation logits of all 2^10
  coalition models (n = 10); `bench10.py` runs every estimator on such a table (exact Shapley ground truth);
  `bench_live.py` runs the n = 50 / 100 federations with live evaluations and a variance-corrected reference;
  `an_confirm.py` is the pre-specified confirmatory analysis; `an_time_ho.py` (time-matched view), `an_fr.py`
  (free-rider values), `write_numbers_r3.py` (writes `manuscript/numbers.tex`), `supp_tables.py` (supplement tables),
  `verify_numbers_r3.py` (independent recomputation of every table cell, head-to-head statistic and gas number from the
  raw result files, plus relational claims of the text), `freeze.sh` (records the hashes), `remote/` (job scripts of the
  GPU server; machine paths are replaced by `$REMOTE_ROOT`).
- `code/r4/`: comparisons run after the confirmation (POST HOC): `new_estimators.py` (SL, i.e. the Shapley value of the
  pairwise game fitted to CALM's 2n+2 coalitions, KernelSHAP on the same coalitions, the scalar "utility form" of CALM,
  their residual-sampling variants, Stratified SVARM, Leverage SHAP, IPSS, ridge CV-beta), `bench_r4.py` (n = 10 tables),
  `bench_live_r4.py` (n = 50 / 100), `predcheck.py` (prediction of coalitions not used in the fit), `an_r4.py`,
  `an_pred.py`, `consistency.py` (the rerun reproduces the confirmatory CALM estimates), `diag_cvbeta.py`,
  `gas_steady.py` (gas of later rounds, incl. beacon-mode rounds), `numbers_r4_part.py` / `verify_r4_part.py` (their keys
  and independent checks), `metrics_r5.py` (settlement metrics: pooled and median error, value paid to the wrong clients,
  Spearman rank correlation, per-client bias by client type, carry-forward and budget curves), `lam_r5.py` (ridge
  sensitivity and conditioning of the logit fit), `numbers_r5_part.py` / `verify_r5_part.py`.
- `code/r5/` (POST HOC, after the fourth review): `bench_lsall.py` ("fit all": CALM's curvature model fitted to every coalition
  CALM evaluates, without residual sampling; development tables -> `results/r5dev/`, held-out n = 10 tables ->
  `results/heldout/posthoc_r6/`), `an_lsall.py` (its analysis), `numbers_r6_part.py` / `verify_r6_part.py`.
  `python code/chain/gas_dispute.py fitonly` measures the fit-only settlement mode (B = 2n + 2, T = 0;
  `results/chain/gas_fitonly.json`).
- `code/chain/CalmLedger.sol`: the settlement contract (Solidity 0.8.24, via-IR). Exact mode for n <= 12 (the trace holds
  the bit maps of all 2^n - 1 coalitions; fraud proof `challengeSet`), sampled mode for larger n (T_s = 2000 seeded
  permutations; `challengeCell`). `code/chain/gas_calm.py` deploys it on a local py-evm chain, runs honest and fraudulent
  rounds for n = 10, 50, 100 in both modes where applicable, and measures gas (`results/chain/gas_calm.json`);
  `results/chain/gas_steady.json` holds later-round gas. `code/chain/gas_dispute.py` exercises the value-dispute checks
  (statistics-tree node, leaf shape, leaf population, aggregate, budget rule, normal equations of the fit): it replays a
  real n = 10 round (all checks revert on honest data; each fraud is proven) and synthetic n = 50 / 100 rounds, and writes
  `results/chain/gas_dispute.json`.
- `experiments/prespec_r3.md`: the pre-specification of the held-out test, written and hashed before any estimator ran on
  held-out data; `logs/prereg_hash.txt` holds its SHA-256 and those of the frozen code. `experiments/iterations.md`: the
  development log with all intermediate numbers. `logs/remote_mus1.log`: every job run on the GPU server, incl. crashed
  attempts (CUDA out-of-memory caused by other users' jobs; crashed attempts produced no output and were restarted).
- `results/heldout/bench/`: per-round estimates of every method, budget and repetition with the exact Shapley values
  (groups A and B); `results/heldout/live/`: the same for group C with the reference and its variance;
  `results/heldout/tables_meta.json`: metadata of the coalition tables (client kinds, weights, measured evaluation time,
  test accuracy); `confirm.json`, `time_matched.json`, `fr.json`: analysis outputs.
  `results/heldout/posthoc_r4/an_r4_ho.json`, `consistency.json`, `predcheck_ho_summary.json` and `results/r4dev/*.json`
  summaries, and `results/heldout/posthoc_r5/` (settlement metrics, ridge sensitivity): analyses of the POST-HOC
  comparisons (run after the confirmation, not part of the pre-specification).
  The raw per-repetition post-hoc estimates (`results/heldout/posthoc_r4/lgK_*.json`, `results/heldout/posthoc_r4_live/`,
  the predictive-check records and the development runs) were distributed in the companion archive `posthoc_raw_CALM.zip` and are included here under `results/`.
- `data/svhn_hf/SHA256SUMS`: hashes of the SVHN parquet files (Hugging Face `ufldl-stanford/svhn`, cropped digits).
- `manuscript/numbers.tex`: every number in the paper, one key per line, with its provenance.

## Reproduction
1. Federations and tables: `python code/r3/rec_logits_gpu.py <dataset> <scenario> <seed> <out>` with the environment of
   `code/r3/remote/heldout_A_rec.sh` / `heldout_B_rec.sh` (one GPU). The coalition tables (about 0.2-0.4 GB each) are
   not included because of their size; the seeds and scripts regenerate them.
2. Estimators: `python code/r3/bench10.py <table.npz> <out.json>` (CPU) and `python code/r3/bench_live.py <ds> mixed <n>
   <seed> <out_dir>` (GPU), as in `code/r3/remote/heldout_A_bench.sh` and `heldout_C.sh`.
3. Analysis and paper numbers: `build.sh` runs `an_confirm.py`, `an_time_ho.py`, `an_fr.py`, the post-hoc analyses
   (`code/r4/an_r4.py`, `consistency.py`, `an_pred.py`, `metrics_r5.py`), `write_numbers_r3.py`, the supplement tables, the figures, LaTeX,
   and `verify_numbers_r3.py`. Everything after step 2 runs from these archives alone,
   except `an_time_ho.py` and the timing and test-accuracy checks of `verify_numbers_r3.py`, which read the coalition tables
   (their values are listed in `tables_meta.json`).
4. Post-hoc runs: `python code/r4/bench_r4.py <table.npz> <out.json>` (CPU) and `python code/r4/bench_live_r4.py <ds> mixed
   <n> <seed> <out_dir> <confirmatory live json>` (GPU).
5. Gas: `python code/chain/gas_calm.py`, `python code/chain/gas_dispute.py` and `python code/r4/gas_steady.py` (needs py-solc-x with solc 0.8.24, eth-tester, py-evm, web3).

## Environment
GPU jobs: Python 3.11, torch 2.5.1+cu124, torchvision 0.20.1, one RTX 4090 per job on a shared server. Analysis: Python
3.12, numpy. Contract: solc 0.8.24, eth-tester with py-evm.
