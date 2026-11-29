# CV-Shapley: release archive (code, protocol, result summaries)

Companion archive of the paper "Unbiased and Budget-Balanced Shapley Valuation of Federated Clients for
On-Chain Reward Settlement" (BlockSys 2027 submission). It contains the supplementary material (PDF), all code,
the experiment protocol, and the result files that the reported numbers are computed from.

## Layout
- `supplementary/supplement.tex`: supplementary material (implementation details, proofs, all tables).
- `code/flv/`: federated simulation (`fl.py`, `data.py`, `models.py`), coalition games (`games.py`) and all estimators
  (`estimators.py`: MC, antithetic, TMC, GTG, KernelSHAP, LOO, OA, CV-Shapley).
- `code/configs.py`: frozen configurations (datasets, models, scenarios, seeds, budgets).
- `code/chain/RewardLedger.sol`: the settlement contract (Solidity 0.8.24).
  `code/chain/gas_real.py`: settles real CV-Shapley estimates (n = 10, 50, 100) on a local py-evm chain, measures gas,
  and checks that the on-chain credits equal the settled values (writes `results/chain/gas_real.json`).
  `code/chain/gas.py`: synthetic-value gas measurement and the revert test for an unbalanced settlement (`results/chain/gas.json`).
- `experiments/`: the pre-specified protocol written before the test runs (`preregistration.md`; the file name is
  historical), its log of deviations and outcomes (`prereg_log.md`), and the development pilot (`pilot_log.md`).
  `logs/prereg_hash.txt` holds the SHA-256 of the protocol file.
- `results/summary/`: per-federation summaries (`test.json`, `dev.json`, `resid.json`, `sens.json`, `timing.json`).
- `results/scal/`: the n = 50 and n = 100 scalability runs (3 FL seeds each, live evaluations).
- `results/chain/`: gas measurements. `results/offline/fmnist_mlp_mixed_s0_6fd9576ab7a1_acc.npz`: the n = 10 estimates
  that `gas_real.py` settles.
- `manuscript/numbers.tex`: every number in the paper, one key per line, with its provenance.
- `figures_src/`: figure scripts (`make_figures.py` reads `manuscript/numbers.tex`; `figstyle.py`, `numbers_io.py` are helpers).

## Pipeline (each step caches its results and can be resumed)
1. `python code/dl_data.py data` downloads MNIST, Fashion-MNIST, CIFAR-10 (torchvision) and Adult (UCI) into `data/`.
2. `python code/run_record.py test` trains the federations and records, for every round, the utilities of all 2^10
   coalitions (`results/games/`). `code/launch.sh` runs it in several single-thread processes (`SHARD`/`NSHARD`); the
   launch and pipeline shell scripts contain absolute paths of the original machine, so adapt them or call the Python
   scripts directly.
3. `python code/run_offline.py results/games/*.npz` runs all estimators (5 budgets, 30 repetitions) on the stored tables
   (`results/offline/`); `cd code && python analyze.py test "*_s[0-4]_*.npz"`, `python resid_analysis.py` and
   `python time_surrogate.py` write `results/summary/`.
4. `python code/run_scal.py <n> <seed>` for n in {50, 100} and seeds {0, 1, 2} (`results/scal/`).
5. `python code/run_sens.py` and `code/analyze_sens.py`: post-hoc local-epoch analysis (`results/sens/`, `results/summary/sens.json`).
6. `PYTHONPATH=<deps> python code/chain/gas.py` and `python code/chain/gas_real.py` (`results/chain/`).
7. `python code/write_numbers.py` writes `manuscript/numbers.tex`; `python code/verify_numbers.py` recomputes every cited
   number from the raw result files with its own implementation and checks 22 relational claims of the text (0 failures in
   the submitted version); `python figures_src/make_figures.py` redraws the data figures. `build.sh` chains steps 7 and
   the LaTeX build (it calls the authors' LaTeX helper scripts; any TeX Live with pdflatex and bibtex works).

What can be reproduced from this archive alone: the gas numbers (step 6 reads only files included here), the
scalability numbers (`results/scal/`), and all figures and tables from `manuscript/numbers.tex`. The raw per-round
utility tables and per-repetition estimates (`results/games/` 193 MB, `results/offline/` 120 MB, `results/sens/` 301 MB)
are not included because of the size limit; steps 2-5 regenerate them with the frozen seeds in `code/configs.py`
(about 10 CPU hours), after which `write_numbers.py` and `verify_numbers.py` run end to end.

## Environment
Experiments: Python 3.12.3, numpy 1.26.4, torch 2.10.0, torchvision 0.25.0, pandas 2.2.3 (CPU only, one thread per
process). Figures: Python 3.14, numpy 2.5.4, matplotlib 3.11.2. EVM: py-evm 0.12.1b1 via eth-tester 0.14.0b1 (Prague
rules), py-solc-x 2.1.0 with solc 0.8.24 (optimizer, 200 runs), eth-abi 6.0.0, eth-utils 6.0.0. The gas scripts use
the public development mnemonic "test test ... junk" of a throw-away local chain; it controls no real funds.

## Data sources and licences
MNIST (LeCun et al., http://yann.lecun.com/exdb/mnist/), Fashion-MNIST (Zalando Research, MIT licence,
https://github.com/zalandoresearch/fashion-mnist), CIFAR-10 (Krizhevsky 2009, https://www.cs.toronto.edu/~kriz/cifar.html;
read from the Hugging Face copy uoft-cs/cifar10, which holds the same images), and Adult (UCI Machine Learning Repository,
CC BY 4.0, https://archive.ics.uci.edu/dataset/2/adult). Use each dataset under its provider's terms. No dataset is
redistributed in this archive.

## Compute
CPU only, no GPU. All runs used single-thread processes; the total is about 12-13 CPU hours (estimated from the log
timestamps): game recording about 4 h, offline estimators about 0.75 h, scalability runs about 6.7 h, local-epoch
analysis about 1 h; gas measurement and builds take minutes.


## Supplementary material

Compile [supplementary/supplement.tex](supplementary/supplement.tex) with pdfLaTeX from the supplementary directory to generate the supplementary PDF. Keep the adjacent manuscript directory available.

If compiling locally, run pdfLaTeX, BibTeX, and then pdfLaTeX twice to resolve the bibliography.
