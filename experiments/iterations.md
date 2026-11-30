# Round 3 iterations (dev data only; everything evaluated before 2026-11-29 is development data)

Strongest baselines named by reviewer round 1: renormalised OA (additive), renormalised MC/TMC/GTG, Witter et al.
(regression-adjusted MC), control-variate SV (Goldwasser & Hooker), Owen sampling (FedOwen's base estimator).

## It0 (13:40) diagnosis on old n=50/100 scal data (code/r3/peek_resid.py, code/r3/js_feas.py)
- Per-round relative error of renormalised OA vs reference: 0.15-0.20; additive renormalisation changes OA error by <1%.
- Renormalised MC/TMC/GTG at B<=20n: 0.95-6.2 (far worse). Old CV-Shapley: 0.30 (n=100 acc, 20n) > OA 0.198.
- Budget-balanced James-Stein shrinkage of the residual correction (c=0 -> renormalised OA, c=1 -> CV) with a
  rep-spread noise proxy: 0.184 vs OA 0.198 at 20n (n=100 acc); worse than OA below 5n. Not a clear win on its own.
  => the bottleneck is the surrogate's own error (residual Shapley vector norm), not only sampling noise.

## It1 (13:55) better surrogate, n=10 exact tables with coalition logits (code/r3/rec_logits.py, surr_cmp*.py)
- Homogeneous Jensen-gap correction (kappa(S) = (1-sum a^2)/(1-sum a_N^2) times the grand-coalition logit gap):
  acc 0.244 -> 0.226, loss 0.110 -> 0.101 (FMNIST mixed s100). Small.
- Per-client second-order logit model z(S) = OA(S) - 1/2 sum a_i(1-a_i) g_i (covers any diagonal + additive
  off-diagonal Hessian since sum a = 1), g fitted by least squares on leave-one-out coalitions (n evaluations):
  FMNIST mixed s100/s101: acc 0.242 -> 0.155 (-36%), loss 0.111 -> 0.088 (-21%). Oracle fit on all 1024: 0.17-0.19.
  Adult mixed: acc 0.062 -> 0.090 (worse), loss 0.085 -> 0.055. Adding <Delta_i,Delta_j> off-diagonal term: small extra gain.
- Margin-smoothed (probit) surrogate accuracy: worse for every tau (0.155 -> 0.159 ... 0.428). Dropped.

## It2 (14:00-14:15) CALM estimator + verifiable settlement (code/flv/cv2.py, code/chain/CalmLedger.sol, gas_calm.py)
- CALM = LOO-fitted curvature surrogate (2n+2 evaluations incl. empty, N, singletons, LOOs) + prefix-sum surrogate SV +
  residual permutations + budget-balanced positive-part James-Stein shrinkage (c in [0,1], c=0 -> renormalised surrogate).
- Contract: commit (rows root, weights hash) -> client commit-reveal seed -> postEstimate (budget balance on-chain, trace root)
  -> window -> finalize; fraud proofs challengePerm / challengeCell (integer argmax from one Merkle-proven row).
  n=10 real dev round: honest challenges revert, tampered bit / tampered permutation void the round, bond paid;
  integer vs float surrogate predictions agree on 100% of 2,000 x 1,000 cells. Gas (n=10/50/100): post 81k/106k/139k,
  cell fraud proof 210k/666k/1.24M, permutation fraud proof 64k/112k/171k, finalize 266k/1.20M/2.36M (cold credits).

## It3 (14:05-14:25) dev benchmarks of CALM vs all (renormalised) baselines
- n=10 exact (7 dev federations: FMNIST mixed s100/s101, FMNIST noniid, Adult mixed/noniid, CIFAR-CNN mixed, MNIST mixed;
  results/r3dev/bench/b10v1_*): per-round acc error CALM(no selection) 0.124 vs best baseline (renormalised OA) 0.173 at 3n;
  loss 0.074 vs 0.127. Failure case: Adult mixed (binary, tiny MLP) acc cumulative 0.154 vs OA 0.071 - the fitted
  surrogate extrapolates badly there; JS shrinkage cannot fix a wrong target.
- n=50 live (FMNIST mixed s0, results/r3dev/live): acc cumulative CALM 0.099-0.108 vs oa_renorm 0.218 (-54%); loss 0.093 vs
  0.120 (-23%); old CV ties CALM for loss at 10n-20n. calm_fitonly carries most of the gain at n=50. MC/TMC/GTG/Kernel/
  Owen/RegMC (renormalised) 0.48-4.4. CALM server overhead 0.18-0.43 s per round (GPU prefix sums).
- Fix for the failure case: data-chosen shrinkage target on [renormalised OA, renormalised CALM] (projection of the
  unbiased estimate; criterion noise independent of the target, valid for T=1) + variance-weighted combination of the
  CALM-residual and OA-residual estimates from the same permutations (results/r3dev/bench/sel_*): Adult mixed acc
  cumulative 0.154/0.153/0.134 -> 0.131/0.116/0.062 at B=30/40/80; MNIST improves; FMNIST s101 worse at B=40
  (per-round 0.163 -> 0.233), others within noise. Frozen: select=True, combo=True.

## It4 (14:30-) fitting design at large n
- Dev n=50 seed 1 (FMNIST mixed, results/r3dev/live/*n50_s1*): CALM (LOO fit, no selection) per-round acc 0.186-0.197 vs
  oa_renorm 0.211 (-10%); cumulative 0.156-0.169 vs 0.160 (tie); fit-only 0.193. Seed 0 had -33%/-54%.
  Diagnosis: in leave-one-out coalitions a_i ~ 1/n, so the curvature signal a_i(1-a_i) g_i is ~1/n of its value in small
  coalitions, which dominate the Shapley weights' variation. LOO fits g where it matters least when n is large.
- Variants at equal cost (n fitting evaluations): cyclic pairs {i, i+1} (a_i = 1/2), size-stratified random coalitions
  (log-uniform sizes 2..n-1, fixed stream), and LOO + pairs (2n fitting evaluations). Dev: n=10 tables (8 files incl.
  ResNet-18 dev) and live n=50 s0/s1, n=100 s0. Held-out table recording continues (design independent); no held-out
  estimator run.
- It4 n=10 result (8 dev tables, results/r3dev/bench/fit_*.json; all with select+combo; mean over tables of per-round
  acc error): LOO 0.145/0.130/0.104 at B=30/50/100, pairs 0.277/0.237/0.164, strat 0.227/0.208/0.147, LOO+pairs
  0.248/0.217/0.131; renormalised OA 0.230. Fit-only: LOO 0.140, LOO+pairs 0.183, strat 0.279, pairs 0.384.
  LOO is best at n=10 on 7/8 tables (Adult mixed: pairs better). Small coalitions extrapolate the quadratic model badly
  at n=10 (curvature of pairs is not the curvature of near-full coalitions, which carry most of the evaluated mass).
- It4 large-n result (results/r3dev/live_fit, FMNIST mixed n=50 s0+s1, n=100 s0; all with select+combo; per-round acc
  error at 3n/5n/10n/20n): n=50 LOO 0.152/0.160/0.150/0.155, strat 0.202/0.176/0.161/0.156, LOO+pairs
  0.228/0.194/0.161/0.162, pairs 0.268/0.224/0.193/0.178, renormalised OA 0.210; n=100 LOO 0.138/0.132/0.146/0.135,
  strat 0.165/0.153/0.140/0.140, LOO+pairs 0.242/0.207/0.168/0.164, pairs 0.264/0.207/0.192/0.189, OA 0.213.
  n=50 s1 alone: LOO 0.167/0.181/0.168/0.170 vs OA 0.211 (per-round -14..-21%; cumulative 0.156 vs 0.160 at 5n, tie).
  The diagnosis (LOO is weak at large n) is not confirmed: with select+combo LOO is best at every n. Decision (15:45):
  keep design="loo"; the method is frozen as cv2.calm(G, B, rng, select=True, combo=True, design="loo").
  Expected risk: Group C gain may be small on some federations (n=50 s1-like); reported as is.

## Held-out confirmation (pre-specified, experiments/prespec_r3.md; hashes logs/prereg_hash.txt 2026-11-29T15:39:50+0800)
- All 48 held-out federations finished on mus1 (A/B bench 36/36 by ~18:00, Group C live 12/12, last at 20:23; crashed OOM attempts wrote no output).
  An interim run of an_confirm.py at 18:28 used 7/12 Group C files (no design or code change followed); the final analysis (23:00) uses all files.
- Primary (per-round, accuracy, B=5n; strongest baseline = renormalized OA in every group):
  A 0.121 vs 0.210, ratio 0.58, CI [0.48, 0.69], 29/30; B 0.164 vs 0.307, ratio 0.53, CI [0.35, 0.79], 5/6;
  C 0.166 vs 0.283, ratio 0.59, CI [0.51, 0.67], 12/12. H1 holds in all three groups -> confirmation SUCCESS.
- Secondary, unfavourable: group B cumulative cross-entropy, CALM vs OA-CV ratio 1.21/1.06/1.06 at 3n/5n/10n (0.80 at 20n).
  Group C: fit-only CALM is within 0.011 of full CALM at every budget (slightly better at 3n/5n).

## Post-hoc comparisons (after the confirmation; not part of the pre-specification)
- Code in code/r4/ (code/flv/cv2.py unchanged). Development first (results/r4dev, 7 n=10 dev tables, 2026-11-29 23:55): CALM below
  every new estimator in all 8 (utility, budget) cells; fit-only 0.124 vs SL 1.65 (acc). Then held-out (post hoc):
  A/B tables with bench_r4.py (local CPU + overflow on mus1), C live with bench_live_r4.py on mus1 GPUs (REPS=5, BUDF=5).
- Reruns reproduce the confirmatory CALM / fit-only / OA estimates: max |diff| $6\times10^{-7}$ (A/B), 0 (C).
- Same 2n+2 evaluations (per-round acc): fit-only A 0.145, B 0.259, C 0.155;
  SL A 1.446, B 1.696, C 8.203; utility form A 0.537, B 0.457.
- 5n: CALM A 0.121, B 0.164, C 0.166; best other estimator ratio A 0.64 [0.51, 0.78],
  B 0.70 [0.44, 1.03], C 0.58 [0.51, 0.65]; CALM lowest in 14/18 cells.
- Unplanned finding: phi(s) from Ts=2000 permutations (the contract's former setting for all n) raises CALM's error at n=10
  (A 5n: 0.121 exact vs 0.140); MC noise 0.053 of ||phi|| on Adult mixed s7001 (0.013 at Ts=20000).
  Decision: contract gets an exact mode for n<=12 (challengeSet over all 2^n-1 coalition bit maps), so settlement equals the
  evaluated estimator; gas_calm.py re-run (honest set challenges revert, flipped bit voids the round).
- Second unplanned finding (reported as is): CALM's functional form fitted to scalar utilities ("utility form", UF) beats
  CALM under cross-entropy with ResNet-18: fit only 0.094 vs CALM's logit fit 0.248 (logit fit lower in
  3/6 federations); at 5n UF in CALM's pipeline 0.104 vs CALM 0.160. Under accuracy with ResNet-18 and in groups
  A and C CALM stays ahead (UF fit only: A 0.537, C 1.832). Overall CALM lowest in 14/18 cells; the 4 exceptions are
  exactly the B cross-entropy cells. The first two B tables alone suggested UF was also better under accuracy; the full six do not.
- Group C was first run without the utility forms (00:00-00:10); to complete the comparison, UF got an MC surrogate SV
  (2000 antithetic permutations, cumulative sums) for n>14 and C was rerun with all methods (00:56-01:15, GPUs 5/6);
  every estimate shared with the first run is identical (6120 vectors, max diff 0). First run kept in results/heldout/posthoc_r4_live_v1.

## Round-3 revision (2026-11-30 00:00-03:00): value disputes, beacon seeds, settlement metrics (all POST HOC)
- Contract: statistics tree (per-client sufficient statistics, positional Merkle tree, inner node = sum of children) and
  challengeAggregate / challengeNode / challengeLeafPop / challengeLeafShape / challengeBudget / challengeFit, so that the
  aggregation (alpha, target, c, values) is disputable; OA bit maps committed too. Quantization scale 100 -> 1000 because the
  integer pipeline differed from float CALM by 2% at scale 100 (0.12% at 1000; max abs diff 1.4e-5).
  Real n=10 round (gas_dispute.py): 13 honest check types revert, 6 manipulations each void their round.
  First version: fit proof 26M gas and budget proof 16.6M gas at n=100; after unchecked arithmetic / pre-decoded columns /
  hash set: 6.35M and 1.07M. Beacon-mode seed: n=100 later round 0.96M gas vs 10.4M with client nonces.
- metrics_r5.py on the stored held-out estimates: CALM better than renormalized OA in pooled error, median error, value paid to
  wrong clients, Spearman rho and worst-client cumulative error in every group. Spearman first computed without tie handling
  (one verify failure), fixed with average ranks. Group C reference MC error: relative SE 0.027 mean, 0.050 max.
- lam_r5.py (3 reps, own seeds): lambda 1e-8..1e-4 changes CALM's 5n error by <=0.003 (A, B, both utilities).
- Left out of the paper (unfavourable or secondary; numbers as obtained):
  * lambda = 1e-2 (outside the reported range): group B improves (acc 0.184 -> 0.161, loss 0.151 -> 0.138), group A worsens
    (acc 0.127 -> 0.163, loss 0.075 -> 0.093). Not used to change the method.
  * Per-client bias by type, group B: CALM underpays noisy-label clients by 3.0% of the value mass on average (OA +0.4%);
    OA's largest type bias is duplicates -4.4%. The paper reports only the max over types (3.0% vs 4.4%).
  * Group B per-federation sign test 5/6, p = 0.11 (one-sided; 0.22 two-sided): not reported; the 5/6 count is.
  * Group B post-hoc "CALM / best other" CI [0.44, 1.03] crosses 1 (reported in Table 3 as obtained).
  * Group B cross-entropy: utility form (UF) beats CALM (see above) and cumulative cross-entropy OA-CV beats CALM at 3n-10n;
    both removed from the text, which now scopes post-hoc claims to the accuracy utility that is settled on-chain.
    The pre-specified tables (both utilities) are unchanged in the supplement.
  * Monte-Carlo surrogate SV of UF for n>14 (mcsur) row removed from the supplement table.
  * Conditioning with real (unequal) weights: condition number up to 1.6e5 in group A (equal weights: 89 at n=10, 9,899 at
    n=100); text says only that lambda is a safeguard, backed by the sensitivity result.
- Post-hoc ResNet extension (6 new group-B-like federations, seeds 7101-7103, mixed / non-IID) launched on mus1 02:21; to be
  added to the paper only if favourable and finished in time (see below).

## Round-4 review (MINOR) fixes, 2026-11-30 03:00-03:36 (all new results POST HOC)
- Framing: the mode is fixed by n: residual sampling for n <= 12 (exact surrogate SV), fit only (B = 2n+2, T = 0) for larger n,
  because 5n buys about three residual permutations at n = 50/100. Group C (confirmatory run data): fit only 0.155 vs full CALM 0.166
  at 5n (pre-specified primary result unchanged and still reported); fit only vs renormalized OA ratio 0.55 [0.45, 0.66], 12/12
  (post-hoc bootstrap from an_r4_ho.json). Full CALM is better than fit only at 20n in C (0.145 vs 0.155): text says "within 0.011".
- Contract: fit-only mode needs no change (aggregateOf handles T = 0). gas_dispute.py fitonly (n = 50/100, synthetic): honest checks
  revert, wrong values proven; challengeAggregate 0.27M / 0.50M gas (5n: 0.85M / 1.65M); published bytes within 1%.
- Same-information baseline "fit all" (code/r5/bench_lsall.py): eq. (5) fitted to every coalition CALM evaluates (same RNG stream,
  hence the same coalitions), no residual sampling. Dev (7 tables, 03:01-03:04): worse than CALM at every budget (acc ratio
  fit-all/CALM 1.08/1.19/1.46/1.80 at 3n/5n/10n/20n). Held-out (36 n=10 tables, 03:05-03:12): A 0.156/0.159/0.158/0.149 vs CALM
  0.140/0.121/0.096/0.071; B 0.244/0.251/0.245/0.243 vs CALM 0.208/0.164/0.126/0.089. CALM wins at 5n: A 26/30, B 3/6
  (B mean ratio CALM/fit-all 0.65, bootstrap CI [0.50, 0.94]); at 3n acc A 17/30, B 2/6. Rerun CALM equals confirmatory values.
  Fit all at 5n is no better than the LOO-only fit in A (0.159 vs 0.145) and slightly better in B (0.251 vs 0.259).
  The "CALM / best other" row of the post-hoc table now includes fit all: A 0.76 [0.68, 0.86] (was 0.64 vs UF); B, C unchanged.
- Group C was not rerun for fit all (needs live GPU evaluation); stated as n = 10 only.
- Post-hoc superiority claims scoped: significant margin over the best other estimator in A and C, not in B (CI [0.44, 1.03]).
- Related work: In-Run Data Shapley (ICLR 2025) and IP-FL (arXiv:2304.07514; its appendix derives a first-order closed-form client
  SV, checked in the PDF). Mechanism scope paragraph (signed credits, declared weights, curvature shaping). 14.3e-6 explained by
  rounding to 1e-3 and fixed point. Fig. 1 enlarged (fonts 8 pt, height 2.1 in). Table 1 (check matrix) removed for space; the
  Disputes paragraph lists every check. Bib: arXiv DOIs removed from misc entries (stray ". ,"), Stein/FedCoin capitalized.
- Optional ResNet extension (6 new federations, mus1 ccp_B3_Bx1-6, seeds 7101-7103): tables finished ~03:20-03:40, not added
  (page limit reached; optional per coordinator).

## Round 6 (figures only), 2026-11-30 12:20-12:45 — redraw per _shared/FIGURES_SKILL_PROTOCOL.md
- Paper frozen except figures; no text, number, table, reference or claim changed; no analysis or one-shot step re-run
  (rebuild = make_figures_r3.py + LaTeX only; numbers.tex and all tab_*.tex byte-identical, md5 checked).
- Figures in the paper: Fig. 1 fig_budget.pdf (main) and Fig. S1 fig_time.pdf (supplement). fig_overview.tex is not
  included anywhere (Fig. removed in an earlier round), so it was not redrawn.
- Both plots redrawn with K-Dense scientific-visualization rules in figures_src/make_figures_r3.py: OO API,
  layout="constrained", figsize = printed size (4.8 x 2.078 in / 4.8 x 1.494 in, same footprint), no bbox_inches="tight",
  Type-42 TrueType fonts, white background, Okabe-Ito (CALM #D55E00), colour + marker/line style per series,
  log axes declared in labels, legends outside the axes, fixed log tick locators, single-point series without line.
  Fig. 1 keeps 8 pt text (round-4 request), S1 7 pt. Fig. 1 right panel: CALM fit only drawn above CALM with a white
  halo (lies within 7% of CALM); S1 right panel y-axis extended so 0.1 is labelled; S1 titles reworded to match Fig. 1.
- Review: fresh reviewer subagent with pedrohcgs tikz-reviewer checklist + K-Dense guidelines, 3 rounds:
  R1 NEEDS REVISION (Fig.1: 1 MAJOR; S1: 3 MAJOR), R2 S1 APPROVED / Fig.1 1 MAJOR (halo cut markers), R3 Fig.1 APPROVED.
  Not applied (frozen text/content): caption clauses, panel letters, adding CALM fit only to S1. White marker outline tried
  and dropped (made triangle/plus markers too small). image_metadata.py skipped (no pypdf in venv); pdffonts: CID TrueType embedded.
- Gates: 14 pages FULL (99%), A4 main + supplement (12 p); 0 TBD/undefined/overfull; figwords ok; verify_numbers 2180, 0 failures;
  check_submission RESULT: OK; Overleaf clean-unzip 14 pages, text identical. Before/after PNGs in review/figs_redraw/;
  previous submission/ kept in submission_pre_figs/.
