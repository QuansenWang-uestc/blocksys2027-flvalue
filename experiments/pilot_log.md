# Pilot (DEV) log, 2026-11-19

DEV = Fashion-MNIST, MLP 784-128-10, mixed scenario, FL seeds 100 and 101, n = 10, 20 rounds, 30 sampling repetitions.
Files: results/games/fmnist_mlp_mixed_s10{0,1}_*.npz, results/offline/*s10{0,1}*, results/summary/dev.json.
Commands: `bash code/launch.sh rec_dev 2 run_record.py dev`; `bash code/launch.sh off_dev 3 run_offline.py <dev games>`;
`python code/analyze.py dev "fmnist_mlp_mixed_s10[01]_*.npz"`; `python code/boot.py results/summary/dev.json acc 2`.

## Bug found and fixed before any result was used
`torch.nn.utils.vector_to_parameters` makes parameters views of the input vector, so local training overwrote θ_t and all
updates were zero in the first smoke test. Fixed by passing clones (flv/fl.py). The smoke test produced no stored result.

## Go / No-Go (accuracy utility, B = 80)
Mean relative cumulative error: CV 0.069; MC 0.369; antithetic 0.344; TMC 0.371; GTG(ε=0.001) 0.377; GTG(ε=0.01) 0.563;
KernelSHAP 0.301; OA alone 0.278; LOO 1.051. Best non-CV baseline = KernelSHAP; CV is 77% lower.
Paired bootstrap (60 seed x rep pairs) of baseline − CV: KernelSHAP 0.232 [0.213, 0.250], all Holm-adjusted p ≤ 0.0008.
Loss utility: same direction (CV 0.035 vs KernelSHAP 0.260). => GO.

## Design decisions frozen on DEV
- Residual sampling: plain permutations (cv). Antithetic residual (cv_anti) is not better at B ≥ 80 (0.070 vs 0.069 acc) and
  worse at B = 20 (its unit cost 2(n−2) does not fit after the n+2 initial evaluations). Kept as ablation.
- Coefficient: β = 1 (unbiased, exact efficiency). Plug-in β (cv_beta) is worse at B = 40/80 (0.399/0.134 vs 0.121/0.069 acc)
  and breaks efficiency (max per-round gap up to ~0.1). Kept as ablation.
- Main budget for tables: B = 80 (7.8% of the 1024 coalitions); curves over B ∈ {20, 40, 80, 160, 320}.

## Observations to report honestly (not design inputs)
- The output-averaging surrogate alone (OA, 11 evaluations) is already a strong but biased estimator (0.278 acc / 0.126 loss).
- With accuracy utility, the exact Shapley value itself does not rank bad clients lowest (AUROC of exact cumulative SV for
  flagging noisy/free-rider clients = 0.45 on DEV); the norm-matched noise free-rider receives a positive cumulative value
  (it shrinks the aggregate step). This is a property of the per-round game, not of any estimator.

## Compute change before TEST (not result-driven)
Small CNN reduced to 8/16 channels and validation set to 500 examples for MNIST and CIFAR-10, because exact 2^10 tables with the
larger CNN would take ~20 min per game on one thread. Decided from timing only. CIFAR-10 is loaded from the Hugging Face copy
`uoft-cs/cifar10` (official images) because the torchvision mirror downloaded at ~100 kB/s.
