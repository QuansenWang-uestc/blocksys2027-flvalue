# Round 3 pre-specification: confirmatory held-out test of CALM (written 2026-11-29, before any held-out run)

Everything evaluated before this file (all R1/R2 federations, all R3 dev runs: seeds 0, 1, 100, 101, 999) is development
data. The design below was chosen on development data only (experiments/iterations.md It0-It4; It4 compared fitting designs and kept leave-one-out) and is now frozen.
Code hashes of the frozen implementation are recorded in logs/prereg_hash.txt next to this file's hash.

## Method under test (frozen)
CALM = `cv2.calm(G, B, rng, select=True, combo=True, design="loo")` (code/flv/cv2.py):
second-order logit surrogate with per-client curvature vectors fitted on the n leave-one-out coalitions and N
(ridge 1e-6); surrogate Shapley value exact for n <= 12, otherwise 2,000 antithetic permutations (prefix sums);
residual permutation sampling with the remaining budget; variance-weighted combination with the OA-residual estimate on
the same permutations; data-chosen shrinkage target on [renormalised OA, renormalised CALM surrogate]; positive-part
James-Stein shrinkage. Budget balanced in every realisation.

## Baselines (all budget balanced; non-balanced ones renormalised additively)
oa_renorm (OA surrogate + additive renormalisation), oa_prop (proportional), cv_old (R2 CV-Shapley: OA control variate,
unbiased), cvbeta_r (control variate with fitted per-client coefficient, Goldwasser & Hooker style), mc_r, tmc_r
(Ghorbani & Zou defaults), gtg_r (eps 1e-3), gtg01_r (eps 1e-2), kernel (paired KernelSHAP with efficiency constraint),
owen_r (halved Owen sampling, the estimator underlying FedOwen), regmc (regression-adjusted MC, Witter et al. style,
additive surrogate). Ablations (not baselines): calm_fitonly, calm_noshrink, calm_nosel, cv_js.

## Held-out data (never used before; seeds 7001, 7002, 7003)
- Group A (n = 10, exact Shapley ground truth from all 2^10 coalition logits): FMNIST-MLP, MNIST-CNN, CIFAR-10-CNN,
  Adult-MLP and SVHN-CNN (SVHN never used before in this project; HF ufldl-stanford/svhn cropped_digits, sha256 of the
  parquet files in data/svhn_hf/SHA256SUMS) x {mixed, noniid} x 3 seeds = 30 federations; 20 rounds, valued rounds
  0, 4, 8, 12, 16 (17 rounds simulated); 10 repetitions per (method, budget).
- Group B (n = 10, exact): CIFAR-10 ResNet-18 (GroupNorm), SGD momentum 0.9, lr 0.02, 2 local epochs, 40 rounds, valued
  rounds 24, 29, 34, 39; {mixed, noniid} x 3 seeds = 6 federations; 10 repetitions.
- Group C (n = 50 and n = 100, live): FMNIST-MLP and SVHN-CNN, mixed scenario, 3 seeds each -> 12 federations; valued
  rounds 0, 2, 4, 6, 8; reference = antithetic permutation MC with 20,000 pairs (independent seed stream), errors corrected
  for the reference variance; 5 repetitions.
Budgets B in {3n, 5n, 10n, 20n} distinct coalition evaluations per round (cache shared within a round).

## Metrics and decision rule
Primary metric: per-round relative L2 error ||phi_hat_t - phi_t|| / ||phi_t|| (each round is settled on-chain on its
own), accuracy utility, B = 5n, mean over valued rounds, repetitions and federations of a group.
Strongest baseline = the baseline (list above) with the lowest group mean at the same (B, utility).
H1 (success) holds in a group if mean(CALM) / mean(strongest baseline) <= 0.90 and the paired bootstrap 95% CI of this
ratio (over federations, 10,000 resamples, seed 0) has upper bound < 1.
The confirmation is a success if H1 holds in all three groups A, B, C.
Secondary (reported in full, no selection): cumulative relative error (code/r3/an_confirm.py), cross-entropy utility, all
budgets, n = 50 and n = 100 separately, wall-clock / time-matched comparison (measured evaluation time), ablations.
The analysis script code/r3/an_confirm.py (per-round statistic added as `per_round` before any held-out run) is frozen
with this file. Each confirmation job writes a *.done marker and refuses to run twice.
If H1 fails in any group, the paper reports that result with exact numbers.

## Status of the held-out data at the time of freezing (2026-11-29 ~15:45)
The held-out federation tables are design independent (FL simulation + logits of all 2^10 coalition models; no estimator,
no Shapley computation). They were recorded on mus1 while It4 ran: all 30 Group A tables and 2 of the 6 Group B tables
(cifar10_r18m mixed s7002, noniid s7002 in progress) exist at freeze time; the other 4 Group B tables are recorded after
the freeze with the same script (two attempts crashed with CUDA OOM caused by other users' jobs on the shared GPU; the
crashed attempts produced no output). No estimator and no exact Shapley value has been computed on any held-out table
before this file and the code hashes were recorded. Group C runs live after the freeze.
