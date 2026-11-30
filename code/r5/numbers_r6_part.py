# Round-6 keys (after the fourth review): fit-only framing, fit-only gas, same-information baseline (all-coalition least
# squares, POST HOC). Executed by code/r3/write_numbers_r3.py after numbers_r5_part.py (uses its put/f3/gi/J).
import json as _j6, os as _o6
_A6 = _j6.load(open(J("results", "heldout", "posthoc_r4", "an_r4_ho.json")))["groups"]
put("phC_red_fvoa_acc", str(round(100 * (1 - _A6["C"]["h2h"]["per_round|acc|fitonly_vs_oa_renorm"]["ratio"]))), "abstract,sec:abl",
    "POST-HOC group C: % reduction of per-round acc error, CALM fit only (2n+2 evaluations) vs renormalized OA")
_D6 = {r["n"]: r for r in _j6.load(open(J("results", "chain", "gas_dispute.json")))["runs"]}
_F6 = {r["n"]: r for r in _j6.load(open(J("results", "chain", "gas_fitonly.json")))["runs"]}
for n_ in (50, 100):
    assert _F6[n_]["T"] == 0 and _F6[n_]["mirror_equals_onchain"] and all(_F6[n_]["honest_reverts"].values())
    put(f"fo_agg_mil_{n_}", f"{_F6[n_]['fraud_gas']['aggregate'] / 1e6:.2f}", "chain", f"challengeAggregate in fit-only mode (T=0, B=2n+2), n={n_}, M gas")
    put(f"dsp_aggmil_{n_}", f"{_D6[n_]['fraud_gas']['aggregate'] / 1e6:.2f}", "chain", f"challengeAggregate at B=5n, n={n_}, M gas")
    put(f"fo_post_{n_}", gi(_F6[n_]["post_estimate"]), "chain", f"postEstimate in fit-only mode, n={n_}")
_LS6 = J("results", "heldout", "posthoc_r6", "an_lsall_ho.json")
if _o6.path.exists(_LS6):
    _L6 = _j6.load(open(_LS6))
    for g, R in _L6.items():
        for u in ("acc", "loss"):
            for B, bf in ((30, 3), (50, 5), (100, 10), (200, 20)):
                r = R[f"{u}|{B}"]
                put(f"ls{g}_{u}_{bf}n", f3(r["lsall"]), "posthoc", f"POST-HOC group {g}: curvature model fitted to all coalitions CALM evaluates at B={bf}n, no residual sampling, per-round {u}")
                put(f"ls{g}_ratio_{u}_{bf}n", f"{1 / r['ratio_ls_over_calm']:.2f}", "posthoc", f"CALM / all-coalition fit, per-round {u}, B={bf}n")
                put(f"ls{g}_wins_{u}_{bf}n", f"{r['calm_wins']}/{R['n_fed']}", "posthoc", "federations where CALM is lower")
    # CALM / best other at 5n (acc), now including the all-coalition fit (n = 10 groups only): the closer competitor wins
    for g in ("A", "B", "C"):
        h = _A6[g]["h2h"]["per_round|acc|5|best_new"] if isinstance(_A6[g]["h2h"].get("per_round|acc|5|best_new"), dict) else None
        best = _A6[g]["h2h"]["per_round|acc|5|best_new"] if h is None else None
        hb = _A6[g]["h2h"][f"per_round|acc|5|calm_vs_{best}"] if best else h
        rat, ci = hb["ratio"], hb["ci95"]
        if g in _L6:
            r = _L6[g]["acc|50"]
            if 1 / r["ratio_ls_over_calm"] > rat:
                rat, ci = 1 / r["ratio_ls_over_calm"], [1 / r["ci95"][1], 1 / r["ci95"][0]]
        put(f"bo{g}_ratio_acc_5n", f"{rat:.2f}", "tab:posthoc", f"POST-HOC CALM / most accurate other post-hoc estimator incl. the all-coalition fit, group {g}, 5n, acc")
        put(f"bo{g}_ci_acc_5n", f"[{ci[0]:.2f}, {ci[1]:.2f}]", "tab:posthoc", "federation bootstrap 95% CI of the same")
