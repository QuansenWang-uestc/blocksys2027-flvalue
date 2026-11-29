# Log appended after the preregistration (preregistration.md is read-only; hash in logs/prereg_hash.txt)

## 2026-11-19 (round 1)
- DEV pilot: GO (see pilot_log.md). Design frozen: plain residual permutations, beta = 1, main budget B = 80.
- Compute change before TEST (timing only): small CNN 8/16 channels, validation 500 examples for MNIST/CIFAR-10.
- TEST: 4 datasets x 2 scenarios x 5 FL seeds (0-4; the preregistration said seeds {0,1,2}, "more if time allows"), plus
  one sanity federation (Adult, softmax regression, honest, seed 0) for Prop. 2. Recorded 16:31-17:09, offline done 17:24.
- Scalability n = 50, seed 0: done 17:46 (results/scal/scal_n50_s0_d848dbf14443.json).
- Scalability n = 100, seed 0: crashed at start (int64 overflow of `1 << i` for i >= 63 in fl.coalition_thetas); no output.
- Session interrupted after 17:46 (API usage limit).

## 2026-11-24 (round 2)
- Integrity check: 43 game tables, 86 offline result files and the n = 50 JSON load completely. No partial file was deleted.
- Bug fix (not result-driven): bit masks for n > 62 are built from Python ints (fl.coalition_thetas, estimators.kernelshap).
  The int64 path is unchanged for n <= 62, so every existing result is unaffected. Smoke test on an additive game: OK.
- Scalability: n = 100 seed 0 rerun with the identical frozen configuration of run_scal.py (5 valued rounds, reference
  500 antithetic pairs, 4000 surrogate permutations, B in {2n, 5n, 10n, 20n}, 5 repetitions). Added FL seeds 1 and 2 for
  n = 50 and n = 100 with the same configuration, so that the scalability study has three seeds.
- Supplementary analysis (not preregistered; stated as such in the paper): local epochs E in {2, 5} on Fashion-MNIST-MLP and
  Adult-MLP, both scenarios, seeds 0-4, same frozen estimators and budgets (configs.SENS, code/run_sens.py,
  results/sens/). Purpose: test the prediction of Prop. 3 that larger updates enlarge the residual game.
- Analysis outcome on TEST (n = 10), recorded before writing: CV-Shapley has the lowest error of all sampling baselines at
  every budget; at B = 20 (one residual permutation) the surrogate alone (OA) is more accurate than CV-Shapley with the
  accuracy utility (0.172 vs 0.203; OA best in 4 of 8 settings). Reported in the paper as an applicability condition.
