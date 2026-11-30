# Post-hoc keys for manuscript/numbers.tex. Executed by code/r3/write_numbers_r3.py (uses its put/f3/gi/J/K).
# Everything computed on held-out tables here is POST-HOC (run after the pre-specified confirmation); keys start with "ph".
import json as _json, os as _os, numpy as _np
_P = J("results", "heldout", "posthoc_r4", "an_r4_ho.json")
_short = lambda m: m.replace("_", "")
if _os.path.exists(_P):
    _A = _json.load(open(_P))["groups"]
    for g in ("A", "B", "C"):
        if g not in _A:
            continue
        T_ = _A[g]["table"]; H_ = _A[g]["h2h"]
        put(f"ph{g}_nfed", str(_A[g]["n_feds"]), "posthoc", f"group {g} federations in the post-hoc comparison")
        for key, v in T_.items():
            u, m, bf = key.split("|")
            put(f"ph{g}_{_short(m)}_{u}_{bf}n", f3(v["per_round_mean"]), "posthoc", f"POST-HOC group {g} per-round {u} {m} B={bf}n")
            put(f"ph{g}_cum_{_short(m)}_{u}_{bf}n", f3(v["cum_mean"]), "posthoc", f"POST-HOC group {g} cumulative {u} {m} B={bf}n")
        for key, h in H_.items():
            if isinstance(h, str):
                continue
            parts = key.split("|")
            metric, u = parts[0], parts[1]
            if metric != "per_round":
                continue
            tag = parts[-1] if len(parts) == 3 else f"{parts[3]}_{parts[2]}n"
            tag = tag.replace("calm_vs_", "cv").replace("fitonly_vs_", "fv").replace("_", "")
            put(f"ph{g}_ratio_{tag}_{u}", f"{h['ratio']:.2f}", "posthoc", f"POST-HOC group {g} per-round {u}: {key}")
            put(f"ph{g}_ci_{tag}_{u}", f"[{h['ci95'][0]:.2f}, {h['ci95'][1]:.2f}]", "posthoc", f"bootstrap CI of the same")
            put(f"ph{g}_wins_{tag}_{u}", f"{h['wins']}/{h['n']}", "posthoc", f"federations where the first method is lower")
        # strongest new estimator at 5n (excluding the same-evaluation ones), per utility
        for u in ("acc", "loss"):
            for bf in (3, 5, 10, 20):
                if f"per_round|{u}|{bf}|best_new" not in H_:
                    continue
                best = H_[f"per_round|{u}|{bf}|best_new"]
                put(f"ph{g}_bestnew_{u}_{bf}n", best.replace("_", "\\_"), "posthoc", "name of the most accurate post-hoc estimator")
                h = H_[f"per_round|{u}|{bf}|calm_vs_{best}"]
                put(f"ph{g}_bestnew_ratio_{u}_{bf}n", f"{h['ratio']:.2f}", "posthoc", f"CALM / {best}")
                put(f"ph{g}_bestnew_ci_{u}_{bf}n", f"[{h['ci95'][0]:.2f}, {h['ci95'][1]:.2f}]", "posthoc", "bootstrap CI")
                put(f"ph{g}_bestnew_wins_{u}_{bf}n", f"{h['wins']}/{h['n']}", "posthoc", "wins of CALM")
    # all cells: is CALM below every post-hoc estimator?
    _cnt = 0; _tot = 0
    for g in [x for x in ("A", "B", "C") if x in _A]:
        for u in ("acc", "loss"):
            for bf in (3, 5, 10, 20):
                if f"per_round|{u}|{bf}|best_new" not in _A[g]["h2h"]:
                    continue
                _tot += 1; best = _A[g]["h2h"][f"per_round|{u}|{bf}|best_new"]
                _cnt += _A[g]["h2h"][f"per_round|{u}|{bf}|calm_vs_{best}"]["ratio"] < 1
    put("ph_calm_below_all_cells", f"{_cnt}/{_tot}", "posthoc", "(group, utility, budget) cells where CALM's per-round error is below every post-hoc estimator")
    _rs = [_A[g]["h2h"][f"per_round|{u}|{bf}|calm_vs_{_A[g]['h2h'][f'per_round|{u}|{bf}|best_new']}"]["ratio"] for g in ("A", "B", "C") if g in _A
           for u in ("acc", "loss") for bf in (3, 5, 10, 20) if f"per_round|{u}|{bf}|best_new" in _A[g]["h2h"]]
    put("ph_bestnew_ratio_max", f"{_np.ceil(max(_rs) * 100) / 100:.2f}", "posthoc", "max over all cells of CALM / most accurate post-hoc estimator, rounded up (text: at most ...)")
    _cl = [(g, u, bf, _A[g]["h2h"][f"per_round|{u}|{bf}|calm_vs_{_A[g]['h2h'][f'per_round|{u}|{bf}|best_new']}"]["ratio"], _A[g]["h2h"][f"per_round|{u}|{bf}|best_new"])
           for g in ("A", "B", "C") if g in _A for u in ("acc", "loss") for bf in (3, 5, 10, 20) if f"per_round|{u}|{bf}|best_new" in _A[g]["h2h"]]
    _win = [r for g, u, bf, r, b in _cl if r < 1]; _exc = [(g, u, bf, r, b) for g, u, bf, r, b in _cl if r >= 1]
    put("ph_win_ratio_max", f"{_np.ceil(max(_win) * 100) / 100:.2f}" if _win else "--", "posthoc", "max CALM / best other over the cells CALM wins, rounded up")
    put("ph_exc_n", str(len(_exc)), "posthoc", "cells where some post-hoc estimator is more accurate than CALM")
    if _exc:
        put("ph_exc_ratio_min", f"{_np.floor(min(r for *_, r, b in _exc) * 100) / 100:.2f}", "posthoc", "min CALM / best other over those cells, rounded down")
        put("ph_exc_ratio_max", f"{_np.ceil(max(r for *_, r, b in _exc) * 100) / 100:.2f}", "posthoc", "max of the same, rounded up")
        put("ph_exc_cells", "; ".join(f"{g} {u} {bf}n {b}" for g, u, bf, r, b in _exc).replace("_", "\\_"), "posthoc", "list of those cells (not used in the text)")
    # same-evaluation: fit only vs SL, factor
    put("ph_sl_over_fitonly_min", f"{int(_np.floor(min(1 / _A[g]['h2h'][f'per_round|{u}|fitonly_vs_sl']['ratio'] for g in ('A', 'B', 'C') if g in _A for u in ('acc', 'loss'))))}",
        "posthoc", "floor of the min over groups/utilities of SL error / fit-only error (text: more than ...)")
    # consistency: CALM in the post-hoc rerun equals the confirmation run (same seeds)
def _sci_up(x):
    """upper bound for 'to within x': mantissa rounded up, typeset as m x 10^e"""
    import math
    if x == 0:
        return "0"
    e = math.floor(math.log10(x)); m = math.ceil(x / 10 ** e - 1e-12)
    if m == 10:
        m, e = 1, e + 1
    return f"${m}\\times10^{{{e}}}$"
_CC = J("results", "heldout", "posthoc_r4", "consistency.json")
if _os.path.exists(_CC):
    _c = _json.load(open(_CC)); put("ph_calm_maxdiff", _sci_up(_c['max_abs_diff']), "posthoc", "max |CALM/fit-only/OA estimate (post-hoc rerun) - same (confirmation run)|, groups A/B")
    if _c.get("entries_C"):
        put("ph_calm_maxdiff_C", _sci_up(_c['max_abs_diff_C']), "posthoc", "same for group C live rerun (GPU)")

# predictive check of the curvature model
for tag, path in (("dev", J("results", "r4dev", "predcheck_dev_summary.json")), ("ho", J("results", "heldout", "posthoc_r4", "predcheck_ho_summary.json"))):
    if not _os.path.exists(path):
        continue
    S_ = _json.load(open(path))
    for sub, o in S_.items():
        sk = {"all": "", "r18m": "B", "notr18": "A"}.get(sub, sub)
        for k, v in o.items():
            if k == "n_rounds":
                put(f"pred_{tag}{sk}_nrounds", str(v), "posthoc" if tag == "ho" else "dev", "rounds in predictive check"); continue
            val = f"{100 * v:.0f}" if k.startswith("R2") else f"{v:.4f}"
            put(f"pred_{tag}{sk}_{k.replace('_', '')}", val, "posthoc" if tag == "ho" else "dev",
                f"{'POST-HOC ' if tag == 'ho' else ''}predictive check {sub}: {k} ({'% of OA logit error removed' if k.startswith('R2') else 'mean |v - vhat|'}) on coalitions of size 2..n-2 unseen by the fit")

# CV-beta diagnosis (dev)
_D = J("results", "r4dev", "diag_cvbeta_dev.json")
if _os.path.exists(_D):
    for B_, o in _json.load(open(_D)).items():
        bf = int(B_) // 10
        put(f"cvb_T_{bf}n", f"{o['T_mean']:.1f}", "dev", f"CV-beta: mean number of permutations at B={bf}n (dev, n=10)")
        put(f"cvb_Tmin_{bf}n", f"{o['T_min']:.0f}", "dev", "min of the same")
        put(f"cvb_orig_mean_{bf}n", f"{o['orig_mean']:.2f}", "dev", "CV-beta (pre-specified) mean per-round error, dev")
        put(f"cvb_orig_max_{bf}n", f"{o['orig_max']:.0f}", "dev", "max of the same")
        put(f"cvb_reg_mean_{bf}n", f"{o['reg_mean']:.2f}", "dev", "ridge CV-beta mean per-round error, dev")

# data availability (sizes from the protocol: int32 rows with logits+curvature, int32 LOO logits (n+1 coalitions), bit maps
# of the CALM and the OA surrogate: exact mode n <= 12: 2*(2^n - 1)*m bits; sampled mode n > 12: 2*Ts*n*m bits, plus the
# residual prefixes 2*T*n*m bits; the statistics tree as measured in results/chain/gas_dispute.json)
_m, _K, _Ts = 1000, 10, 2000
_DS = {r["n"]: r for r in _json.load(open(J("results", "chain", "gas_dispute.json")))["runs"]}
for n_ in (10, 50, 100):
    rows = _m * (1 + 8 * n_ * _K); loo = _m * 4 * (n_ + 1) * _K
    trace = 2 * ((2 ** n_ - 1) if n_ <= 12 else (_Ts + _DS[n_]["T"]) * n_) * _m / 8
    tot = rows + loo + trace + _DS[n_]["stats_bytes"]
    put(f"da_rows_mb_{n_}", f"{rows / 1e6:.1f}", "chain", f"rows bytes/1e6, m={_m}, K={_K}, n={n_}: m*(1 + 2*4*n*K)")
    put(f"da_loo_mb_{n_}", f"{loo / 1e6:.1f}", "chain", "leave-one-out and full logits m*4*(n+1)*K bytes /1e6")
    put(f"da_trace_mb_{n_}", f"{trace / 1e6:.2f}" if n_ <= 12 else f"{trace / 1e6:.1f}", "chain", "bit maps (CALM and OA) /1e6: 2(2^n-1)m/8 if n<=12 else 2(Ts+T)nm/8, Ts=2000")
    put(f"da_total_mb_{n_}", f"{tot / 1e6:.1f}", "chain", "sum incl. the statistics tree")
    put(f"da_blobs_{n_}", str(int(_np.ceil(tot / 131072))), "chain", "EIP-4844 blobs of 131072 bytes")

# steady-state gas
_GS = J("results", "chain", "gas_steady.json")
if _os.path.exists(_GS):
    for r in _json.load(open(_GS))["runs"]:
        n_ = r["n"]; st = r["rounds"][-1]
        put(f"gas_fin_steady_{n_}", gi(st["finalize"]), "tab:gas", f"gas_steady.json n={n_} finalize, third round (credit slots already non-zero)")
        put(f"gas_round_steady_mil_{n_}", f"{st['total'] / 1e6:.1f}", "chain", "steady-state honest round total, millions")
        put(f"gas_nonce_share_{n_}", f"{100 * n_ * st['nonce'] / st['total']:.0f}", "chain", "share of client nonce transactions in the steady-state round total, %")

# pre-specification hash (recorded before any held-out estimator run)
for _l in open(J("logs", "prereg_hash.txt")):
    if _l.strip().endswith("experiments/prespec_r3.md"):
        put("prespec_hash", _l.split()[0][:16], "exp", "first 16 hex digits of sha256(experiments/prespec_r3.md), logs/prereg_hash.txt")
        put("prespec_hash_full", _l.split()[0], "exp", "sha256(experiments/prespec_r3.md)")
put("prespec_time", "2026-11-29 15:39 CST", "exp", "time the pre-specification hash was recorded (logs/prereg_hash.txt header)")
# group B: one-sided sign test of the per-federation wins (robust summary for 6 federations)
if "hoB_wins_acc_5n" in K:
    _w, _n = map(int, K["hoB_wins_acc_5n"][0].split("/"))
    from math import comb as _comb
    put("hoB_sign_p", f"{sum(_comb(_n, k) for k in range(_w, _n + 1)) / 2 ** _n:.2f}", "results", "one-sided sign test P(X >= wins), n = federations of group B")

# Table 1 (positioning): error ranges at 5n, group A, per-round accuracy
def _rng(keys):
    vals = [float(K[k][0]) for k in keys if k in K]
    if not vals:
        return None
    lo, hi = min(vals), max(vals)
    return f3(lo) if len(vals) == 1 or f3(lo) == f3(hi) else f"{lo:.2f}--{hi:.2f}"
for tag, keys in (("mc", ["tab_A_pr_acc_mcr_5n", "tab_A_pr_acc_kernel_5n"]),
                  ("tmc", ["tab_A_pr_acc_tmcr_5n", "tab_A_pr_acc_gtgr_5n", "tab_A_pr_acc_gtg01r_5n", "tab_A_pr_acc_owenr_5n"]),
                  ("cv", ["tab_A_pr_acc_cvold_5n", "tab_A_pr_acc_cvbetar_5n", "tab_A_pr_acc_regmc_5n"]),
                  ("lev", ["phA_levshap_acc_5n"]), ("new", ["phA_ssvarm_acc_5n", "phA_ipss_acc_5n"]),
                  ("sl", ["phA_sl_acc_0n"]), ("oa", ["tab_A_pr_acc_oarenorm_5n"]), ("calm", ["tab_A_pr_acc_calm_5n"])):
    r = _rng(keys)
    if r is not None:
        put(f"pos_err_{tag}", r, "tab:position", "range of group-A per-round acc errors at 5n over " + ", ".join(keys))
