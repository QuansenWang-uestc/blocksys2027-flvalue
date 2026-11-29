# Preregistration (written 2026-11-19 before any pilot run)

## Problem and target quantity
Per-round federated Shapley value of the gradient-reconstruction game used by MR (Song et al. 2019) and
GTG-Shapley (Liu et al. 2022): for round t with global model θ_t, client updates Δ_i (FedAvg weights n_i),
v_t(S) = U(θ_t + Σ_{i∈S} n_i Δ_i / Σ_{i∈S} n_i), v_t(∅) = U(θ_t). U = accuracy on a server validation set
(primary) and negative mean cross-entropy (secondary). Ground truth: exact SV by enumerating all 2^n
coalitions (n = 10). Cumulative SV = Σ_t φ_t (what a reward contract pays out).

## Method under test (CV-Shapley)
Surrogate game s_t(S) = U(Σ_{i∈S} α_i(S) f(X_val; θ_t + Δ_i)), α_i(S) = n_i/Σ_{j∈S} n_j, s(∅)=U(θ_t).
φ̂ = φ(s) + permutation-MC estimate of φ(v − s). φ(s) is computed exactly for n ≤ 12 (enumeration on cached
outputs, no network forward passes) and by 20,000 cheap permutations for larger n.
Design choices still open for the pilot (decided on DEV only, then frozen): (a) plain vs antithetic permutations
for the residual game; (b) coefficient β = 1 (unbiased) vs a plug-in β̂.

## Baselines (default configurations of the original papers where they exist)
Exact/MR (2^n evaluations), LOO, permutation MC (Castro et al. 2009), antithetic permutation MC (Mitchell et al. 2022),
TMC-Shapley (Ghorbani & Zou 2019; tolerance 0.01 of full score, truncate after >5 consecutive positions, as in the
authors' code), GTG-Shapley (Liu et al. 2022; guided first position, within/between-round truncation; the paper gives
no threshold values, we fix ε_i = ε_b = 0.001 a priori and also report ε = 0.01), KernelSHAP with paired sampling and
exact efficiency constraint (Lundberg & Lee 2017; Covert & Lee 2021), output-averaging surrogate alone (OA-SV, ablation).

## Budget and metrics
Budget B = number of distinct coalition utility evaluations per round (cache shared within a round), B ∈ {20, 40, 80, 160, 320}
for n = 10. A new sampling unit (permutation / permutation pair / coalition pair) starts only if its worst-case cost fits.
Primary metric: relative L2 error of the cumulative SV vector, ||Σ_t φ̂_t − Σ_t φ_t|| / ||Σ_t φ_t||, averaged over 30 repetitions
(independent sampling seeds) per FL run. Secondary: mean per-round relative L2 error, Spearman ρ with exact cumulative SV,
per-round efficiency gap |Σ_i φ̂_i − (v(N) − v(∅))|, AUROC for flagging bad clients (noisy-label and free-rider) by low cumulative
value, wall time per round.

## Data / models / scenarios
Datasets: MNIST (small CNN), Fashion-MNIST (MLP 784-128-10), CIFAR-10 (small CNN), Adult (MLP 2 hidden layers). n = 10 clients,
Dirichlet(α = 0.5) label partition, FedAvg with all clients per round, 1 local epoch, SGD.
Scenarios: (i) non-IID honest; (ii) mixed quality: 2 clients with 50% label noise, 1 free-rider (random-noise update with a claimed
average data size), 1 duplicated client (copy of another client's data).
Scalability: Fashion-MNIST MLP with n = 50 and n = 100 clients (reference = high-budget permutation MC, independent seeds).

## Splits
DEV = Fashion-MNIST MLP, mixed scenario, FL seeds {100, 101}. All design choices use DEV only.
TEST = all four datasets x two scenarios x FL seeds {0, 1, 2} (more seeds if time allows), run once with the frozen configuration.

## Go / No-Go rule (on DEV, budget B = 80, accuracy utility)
GO if CV-Shapley's mean relative cumulative error is at least 20% lower than the best of {MC, antithetic MC, KernelSHAP, TMC, GTG}
and the paired bootstrap 95% CI of the difference (over FL seed x repetition) excludes 0. Otherwise at most two design revisions on DEV,
then pivot to an analysis paper (and flag it in README).

## Statistics
Mean ± std over FL seeds (each seed averaged over 30 sampling repetitions); paired bootstrap (10,000 resamples) over seed x repetition
for CV vs each baseline at each budget, Holm correction across baselines.

## Blockchain part
Solidity settlement contract compiled with solc 0.8.24 and executed on a local py-evm chain (eth-tester); measure gas of
(a) direct per-round settlement of n signed values with an on-chain budget-balance check and (b) Merkle-root commit + per-client claim,
for n ∈ {10, 50, 100}. Only measured gas is reported; no fiat prices.
