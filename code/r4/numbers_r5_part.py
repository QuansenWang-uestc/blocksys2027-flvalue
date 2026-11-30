# Value-dispute gas, beacon seeds, settlement metrics, ridge sensitivity. Executed by code/r3/write_numbers_r3.py after
# numbers_r4_part.py (uses its put/f3/gi/J/K). Metric and ridge keys are POST-HOC (computed after the confirmation).
import json as _json, os as _os, math as _math
# ---- value disputes (results/chain/gas_dispute.json, code/chain/gas_dispute.py)
_D = _json.load(open(J("results", "chain", "gas_dispute.json")))
for r in _D["runs"]:
    n_ = r["n"]; fg = r["fraud_gas"]
    assert r["mirror_equals_onchain"] and all(r["honest_reverts"].values()), n_
    put(f"dsp_post_{n_}", gi(r["post_estimate"]), "chain", f"gas_dispute.json postEstimate with statistics root and parameters, n={n_}")
    put(f"dsp_agg_{n_}", gi(fg["aggregate"]), "chain,tab:s-gas", f"challengeAggregate (successful), n={n_}")
    put(f"dsp_fit_{n_}", gi(fg["fit"]), "chain,tab:s-gas", f"challengeFit (successful), n={n_}")
    put(f"dsp_budget_{n_}", gi(fg["budget"]), "chain,tab:s-gas", f"challengeBudget (successful), n={n_}")
    put(f"dsp_pop_{n_}", gi(fg.get("leaf_pop", fg.get("leaf_pop_pair", 0))), "tab:s-gas", f"challengeLeafPop (successful), n={n_}")
    put(f"dsp_node_{n_}", gi(max(v for k, v in fg.items() if k.startswith("node"))), "tab:s-gas", f"challengeNode (successful), max over tested levels, n={n_}")
    put(f"dsp_max_{n_}", gi(max(fg.values())), "chain,intro", f"largest successful value-dispute proof, n={n_}")
    put(f"dsp_maxmil_{n_}", f"{max(fg.values()) / 1e6:.1f}", "chain", f"same in millions, n={n_}")
    put(f"dsp_stats_mb_{n_}", f"{r['stats_bytes'] / 1e6:.1f}", "chain", f"published statistics tree (payloads + int64 node vectors), MB, n={n_}")
    put(f"dsp_T_{n_}", str(r["T"]), "chain", f"residual permutations at B=5n in the dispute run, n={n_}")
_r10 = [r for r in _D["runs"] if r["n"] == 10][0]
assert _r10["T"] == _r10["T_cv2"] and _r10["tampered_leaf_passes_aggregate_and_node"] and _r10["voided_round_cannot_finalize"] and _r10["fit_honest_violations"] == 0
put("dsp_kinds_10", str(len(_r10["fraud_gas"])), "chain", "manipulations tested on the real n=10 round, each voids its round")
put("dsp_honest_10", str(len(_r10["honest_reverts"])), "chain", "honest challenge types that revert on the real n=10 round")
put("dsp_maxdiff_10", f"{_math.ceil(_r10['max_abs_diff_vs_float_calm'] * 1e6 * 10) / 10:.1f}", "chain", "max |integer-pipeline value - float CALM value| on the real n=10 round, units of 1e-6 (rounded up)")
put("dsp_reldiff_10", f"{_math.ceil(_r10['rel_diff_vs_float_calm'] * 1000) / 10:.1f}", "chain", "relative difference of the same vectors, % (rounded up)")
put("dsp_fitcoords_10", gi(_r10["fit_honest_coords_checked"]), "chain", "coordinates (example, class) at which the honest curvature satisfies the on-chain fit check")
put("int_float_agree_oa_sets", f"{100 * _r10['int_float_agreement_oa_sets']:.2f}", "chain", "integer vs float OA predictions over all coalitions x 1000 examples, n=10")
put("dsp_runtime_kb", f"{_D['runtime_bytes'] / 1000:.1f}", "chain", "deployed contract size, kB (EIP-170 limit 24.6 kB)")
# ---- beacon seed (results/chain/gas_steady.json)
for r in _json.load(open(J("results", "chain", "gas_steady.json")))["runs"]:
    n_ = r["n"]; b = r["beacon_rounds"][-1]
    put(f"gas_round_beacon_{n_}", gi(b["total"]), "chain", f"beacon-mode honest round total (commit, fixSeed, post, finalize), steady state, n={n_}")
    put(f"gas_round_beacon_mil_{n_}", f"{b['total'] / 1e6:.2f}", "chain", "same in millions")
    put(f"gas_fixseed", gi(b["fix_seed"]), "chain", "fixSeed (beacon mode)")
    put(f"gas_round_beacon_eth_{n_}", f"{b['total'] * 0.01e-9:.1e}".replace("e-0", "\\times10^{-") + "}", "chain", "ETH per beacon round at 0.01 gwei")
# ---- settlement-oriented metrics (POST-HOC, results/heldout/posthoc_r5/metrics_r5.json, code/r4/metrics_r5.py)
_M = _json.load(open(J("results", "heldout", "posthoc_r5", "metrics_r5.json")))
_mk = {"per_round_med": "med", "pooled": "pool", "moved": "moved", "spearman": "rho"}
for g in "ABC":
    for u in ("acc", "loss"):
        for k, s in _mk.items():
            h = _M[g][u]["calm_vs_oa"][k]
            put(f"mt{g}_{s}_calm_{u}", f3(h["calm"]), "posthoc", f"POST-HOC group {g} {u} 5n {k}: CALM")
            put(f"mt{g}_{s}_oa_{u}", f3(h["oa"]), "posthoc", f"POST-HOC group {g} {u} 5n {k}: renormalised OA")
            put(f"mt{g}_{s}_ratio_{u}", f"{h['ratio']:.2f}", "posthoc", "CALM / OA")
            put(f"mt{g}_{s}_hi_{u}", f"{h['ci95'][1]:.2f}", "posthoc", "upper end of the bootstrap 95% CI of the ratio")
            put(f"mt{g}_{s}_wins_{u}", f"{h['wins']}/{h['n']}", "posthoc", "federations where CALM is better")
        T_ = _M[g][u]["table"]
        put(f"cf{g}_{u}", f"{T_['carry_forward']['per_round_mean']:.2f}", "posthoc", f"POST-HOC carry-forward baseline per-round error, group {g}, {u}")
        put(f"cf{g}_calm_{u}", f3(T_["calm_t1"]["per_round_mean"]), "posthoc", "CALM 5n on the same rounds (all but the first stored)")
    bt = _M[g]["bias_by_type"]
    for m, s in (("calm", "calm"), ("oa_renorm", "oa")):
        for typ in ("noisy", "freerider", "duplicate", "honest"):
            if typ in bt[m]:
                put(f"bt{g}_{typ}_{s}", f"{100 * bt[m][typ]['mean']:.1f}", "posthoc", f"POST-HOC mean cumulative signed error of {typ} clients, % of sum_t ||phi_t||_1, acc 5n, {m}")
        put(f"bt{g}_worst_{s}", f"{100 * bt[m]['worst_mean_over_feds']:.1f}", "posthoc", f"mean over federations of the largest |cumulative error| of a client, %, {m}")
put("refseC_acc_mean", f"{_M['C']['acc']['ref']['rel_se_mean']:.3f}", "exp", "group C reference: mean relative standard error sqrt(tr V)/||phi||, acc")
put("refseC_acc_max", f"{_M['C']['acc']['ref']['rel_se_max']:.3f}", "exp", "max of the same")
put("refseC_loss_mean", f"{_M['C']['loss']['ref']['rel_se_mean']:.3f}", "exp", "same, cross-entropy")
put("refseC_loss_max", f"{_M['C']['loss']['ref']['rel_se_max']:.3f}", "exp", "max, cross-entropy")
_bc = _M["budget_curve"]["C"]
for u in ("acc", "loss"):
    for bf in (3, 20):
        put(f"bcC_ns_{u}_{bf}n", f3(_bc[u]["calm_noshrink"][str(bf)]), "results", f"group C CALM without shrinkage (c=1), per-round {u}, {bf}n (confirm.json)")
        put(f"bcC_calm_{u}_{bf}n", f3(_bc[u]["calm"][str(bf)]), "results", f"group C CALM per-round {u}, {bf}n")
    # budget at which the 1/sqrt(B) extrapolation of the unbiased variant from 20n reaches CALM's 20n error
    put(f"bcC_cross_{u}", str(int(_math.ceil(20 * (_bc[u]["calm_noshrink"]["20"] / _bc[u]["calm"]["20"]) ** 2 / 5) * 5)), "results",
        f"EXTRAPOLATION: 20n*(err_c=1(20n)/err_CALM(20n))^2, rounded up to a multiple of 5 (budget factor), {u}")
for g in ("A", "B"):
    put(f"predlossabs{g}_calm", f"{_M['pred'][g]['loss_abs']['calm']:.3f}", "posthoc", f"predictive check, mean |v - vhat| (CE) of unseen coalitions, logit fit, group {g}")
    put(f"predlossabs{g}_sccurv", f"{_M['pred'][g]['loss_abs']['sccurv']:.3f}", "posthoc", "same, utility form")
    put(f"predlossabs{g}_oa", f"{_M['pred'][g]['loss_abs']['oa']:.3f}", "posthoc", "same, OA")
# ---- ridge sensitivity and conditioning (POST-HOC, results/heldout/posthoc_r5/lam_r5.json, code/r4/lam_r5.py)
_L = _json.load(open(J("results", "heldout", "posthoc_r5", "lam_r5.json")))
_dmax = max(abs(_L["groups"][g][f"{u}|{l:g}"] - _L["groups"][g][f"{u}|1e-06"]) for g in "AB" for u in ("acc", "loss") for l in (1e-8, 1e-4))
put("lam_dmax", f"{_math.ceil(_dmax * 1000) / 1000:.3f}", "posthoc", "max |error(lambda) - error(1e-6)| over lambda in {1e-8, 1e-4}, groups A/B, both utilities, 5n (rounded up)")
for g in "AB":
    for u in ("acc", "loss"):
        for l, s in ((1e-6, "6"), (1e-2, "2")):
            put(f"lam{g}_{u}_{s}", f3(_L["groups"][g][f"{u}|{l:g}"]), "posthoc", f"POST-HOC CALM 5n per-round error, ridge {l:g}, group {g}, {u} (3 reps, own seeds)")
for n_ in ("10", "100"):
    e = _L["equal_weights"][n_]
    put(f"eigmin_eq_{n_}", f"{e['eig_min']:.1e}".replace("e-0", "\\times10^{-") + "}", "method", f"smallest eigenvalue of M^T M, equal weights, n={n_}")
    put(f"cond_eq_{n_}", gi(e["cond"]), "method", f"condition number of M^T M, equal weights, n={n_}")
    put(f"lamratio_eq_{n_}", f"{100 * e['lam_over_eigmin']:.2f}" if n_ == "10" else f"{100 * e['lam_over_eigmin']:.0f}", "method", f"lambda / smallest eigenvalue, %, equal weights, n={n_}")
# summary keys used in the text
for m, s in (("calm", "calm"), ("oa_renorm", "oa")):
    put(f"bt_absmax_{s}", f"{100 * max(abs(_M[g]['bias_by_type'][m][t]['mean']) for g in 'ABC' for t in _M[g]['bias_by_type'][m] if isinstance(_M[g]['bias_by_type'][m][t], dict)):.1f}",
        "posthoc", f"largest |mean cumulative signed error| of a client type over groups A-C, %, acc 5n, {m}")
_cfs = [_M[g]["acc"]["table"]["carry_forward"]["per_round_mean"] for g in "ABC"]
put("cf_min_acc", f"{min(_cfs):.2f}", "posthoc", "smallest carry-forward per-round error over groups, acc"); put("cf_max_acc", f"{max(_cfs):.2f}", "posthoc", "largest")
put("exact_min_B", f"{1024 * float(K['tm_B_teval_ms'][0]) / 60000:.1f}", "exp", "minutes for the 1024 coalition evaluations of exact SV per round, ResNet-18, from tm_B_teval_ms")
