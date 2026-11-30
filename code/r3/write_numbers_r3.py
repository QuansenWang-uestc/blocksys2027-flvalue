"""Round 3: write manuscript/numbers.tex (single source of numbers) from result files.
Sources: results/chain/gas_calm.json, results/heldout/confirm.json (an_confirm.py), results/heldout/tables/*.npz,
results/heldout/bench/*.json, results/heldout/live/*.json, results/r3dev (dev only, labelled)."""
import os, json, glob, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
J = lambda *p: os.path.join(ROOT, *p)
K = {}


def put(key, val, where, prov):
    K[key] = (val, where, prov)


def f3(x):
    return f"{x:.3f}"


def gi(x):
    return f"{int(round(x)):,}".replace(",", "{,}")


# ---------------------------------------------------------------- gas (CalmLedger)
G = json.load(open(J("results", "chain", "gas_calm.json")))
for r in G["runs"]:
    n = r["n"]
    put(f"gas_commit_{n}", gi(r["commit_round"]), "tab:gas", f"gas_calm.json n={n} commitRound")
    put(f"gas_nonce_{n}", gi(r["commit_nonce_mean"] + r["reveal_nonce_mean"]), "tab:gas", f"mean commitNonce + mean revealNonce over {n} clients")
    put(f"gas_post_{n}", gi(r["post_estimate"]), "tab:gas,intro,chain", f"postEstimate n={n}")
    put(f"gas_finalize_{n}", gi(r["finalize"]), "tab:gas", f"finalize n={n} (cold credit slots)")
    put(f"gas_fraudperm_{n}", gi(r["fraud_perm"]), "tab:gas", f"challengePerm (successful) n={n}")
    put(f"gas_fraudcell_{n}", gi(r["fraud_cell"]), "tab:gas,intro,chain", f"challengeCell (successful) n={n}")
    put(f"gas_deploy_{n}", gi(r["deploy"]), "tab:gas caption", f"deployment n={n} (registers n clients)")
    if n == 100:
        put("gas_trace_depth_100", str(r["trace_depth"]), "chain", "Merkle depth of the trace tree, n=100, 2e5+18 leaves")
    tot = r["commit_round"] + r["post_estimate"] + r["finalize"] + n * (r["commit_nonce_mean"] + r["reveal_nonce_mean"])
    put(f"gas_round_total_{n}", gi(tot), "chain", f"all honest-round transactions n={n}: commit + post + finalize + n nonce commit/reveal")
    put(f"gas_round_mil_{n}", f"{tot / 1e6:.1f}", "chain", f"same in millions of gas")
    put(f"gas_round_eth_l2_{n}", f"{tot * 0.01e-9:.1e}".replace("e-0", "\\times10^{-") + "}", "chain", f"ETH per round at an assumed 0.01 gwei gas price (rollup-level), n={n}")
assert all(r["honest_perm_reverts"] and r["honest_cell_reverts"] and r["bond_paid_to_challenger"] for r in G["runs"])
put("int_float_agree", f"{100 * G['int_float_agreement_n10']:.1f}", "chain", "integer vs float surrogate prediction agreement, 200 perms x 10 prefixes x 1000 examples, n=10 FMNIST dev round")
_ex = [r for r in G["runs"] if "fraud_set" in r]
assert _ex and all(r["honest_set_reverts"] and r["exact_round_voided"] for r in _ex)
for r in _ex:
    put(f"gas_fraudset_{r['n']}", gi(r["fraud_set"]), "tab:s-gas,chain", f"challengeSet (successful, exact mode) n={r['n']}")
put("int_float_agree_sets", f"{100 * G['int_float_agreement_n10_sets']:.1f}", "chain", "integer vs float surrogate agreement over all 1023 coalitions x 1000 examples, n=10 FMNIST dev round")

# ---------------------------------------------------------------- held-out confirmation
CF = J("results", "heldout", "confirm.json")
if os.path.exists(CF):
    C = json.load(open(CF))
    reds = []
    for g, key in (("A", "hoA"), ("B", "hoB"), ("C", "hoC")):
        if g not in C["groups"]:
            continue
        H = C["groups"][g]["head2head"]
        for metric, mk in (("per_round", ""), ("cumulative", "cum_")):
            for u in ("acc", "loss"):
                for bf in (3, 5, 10, 20):
                    h = H.get(f"{metric}|{u}|{bf}")
                    if h is None:
                        continue
                    t = f"{key}_{mk}"
                    put(f"{t}calm_{u}_{bf}n", f3(h["calm"]), "results", f"group {g} {metric} {u} B={bf}n mean over {h['n']} federations")
                    put(f"{t}base_{u}_{bf}n", f3(h["base"]), "results", f"strongest baseline ({h['best_baseline']}) same setting")
                    put(f"{t}basename_{u}_{bf}n", h["best_baseline"].replace("_", "\\_"), "results", "name of strongest baseline")
                    put(f"{t}ratio_{u}_{bf}n", f"{h['ratio']:.2f}", "results", "CALM / strongest baseline")
                    put(f"{t}ci_{u}_{bf}n", f"[{h['ci95'][0]:.2f}, {h['ci95'][1]:.2f}]", "results", "paired bootstrap 95% CI over federations")
                    put(f"{t}red_{u}_{bf}n", f"{100 * (1 - h['ratio']):.0f}", "results", "error reduction in %")
                    put(f"{t}wins_{u}_{bf}n", f"{h['wins']}/{h['n']}", "results", "federations where CALM < strongest baseline")
                    if metric == "per_round" and u == "acc" and bf == 5:
                        reds.append(100 * (1 - h["ratio"]))
    if reds:
        put("ho_red_min", f"{min(reds):.0f}", "conclusion", "min over groups of primary error reduction")
        put("ho_red_max", f"{max(reds):.0f}", "conclusion", "max over groups of primary error reduction")

# ---------------------------------------------------------------- held-out main table (all methods, B = 5n)
TAB_PRE = r'''\begin{table}[t]
\centering
\caption{Held-out test at $B=5n$ (accuracy utility): mean relative error of the per-round (``round'') and cumulative (``cum.'') values over federations, rounds and repetitions (10 per round in A and B, 5 in C). Bold: lowest; TMC and GTG ($\epsilon{=}10^{-2}$): Tables S2--S4. Ablations remove parts of CALM (OA-CV + JS: no curvature fit). CV-$\beta$ is unstable with \res{cvb_T_3n}--\res{cvb_T_5n} permutations (Section~S5). Last rows: CALM / strongest baseline, paired bootstrap 95\% CI.}\label{tab:heldout}
\setlength{\tabcolsep}{3.4pt}
\scriptsize
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & \multicolumn{2}{c}{A: $n{=}10$, 5 datasets} & \multicolumn{2}{c}{B: $n{=}10$, ResNet-18} & \multicolumn{2}{c}{C: $n{=}50,100$} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}
Method & round & cum. & round & cum. & round & cum. \\
\midrule
'''
TAB_POST = r'''\midrule
CALM / strongest & \res{hoA_ratio_acc_5n} & \res{hoA_cum_ratio_acc_5n} & \res{hoB_ratio_acc_5n} & \res{hoB_cum_ratio_acc_5n} & \res{hoC_ratio_acc_5n} & \res{hoC_cum_ratio_acc_5n} \\
95\% CI & \res{hoA_ci_acc_5n} & \res{hoA_cum_ci_acc_5n} & \res{hoB_ci_acc_5n} & \res{hoB_cum_ci_acc_5n} & \res{hoC_ci_acc_5n} & \res{hoC_cum_ci_acc_5n} \\
\bottomrule
\end{tabular}
\end{table}'''
TAB_METHODS = ["calm", "oa_renorm", "oa_prop", "cv_old", "cvbeta_r", "mc_r", "tmc_r", "gtg_r", "gtg01_r", "kernel", "owen_r", "regmc",
               "calm_fitonly", "calm_noshrink", "calm_nosel", "cv_js"]
FIXEDM = {"oa_renorm", "oa_prop", "calm_fitonly"}
RAW = {}
if os.path.exists(CF):
    best = {}
    for g in ("A", "B", "C"):
        if g not in C["groups"]:
            continue
        T = C["groups"][g]["table"]
        for metric, mk in (("per_round_mean", "pr"), ("cum_mean", "cum")):
            for u in ("acc", "loss"):
                vals = {}
                for mth in TAB_METHODS:
                    for bf in (3, 5, 10, 20):
                        e = T.get(f"{u}|{mth}|{0 if mth in FIXEDM else bf}")
                        if e is None:
                            continue
                        v = e[metric]
                        put(f"tab_{g}_{mk}_{u}_{mth.replace('_', '')}_{bf}n", f3(v) if v < 10 else f"{v:.1f}", "tab:heldout / supp", f"group {g} {metric} {u} {mth} B={bf}n")
                        if bf == 5:
                            vals[mth] = v
                            RAW[(g, mk, u, mth)] = v
                base_only = {k: v for k, v in vals.items() if k in TAB_METHODS[:12]}
                best[(g, mk, u)] = min(base_only, key=base_only.get) if base_only else None
    # the table file references keys only
    names = {"calm": "\\textbf{CALM}", "oa_renorm": "OA, renorm.\\ add.", "oa_prop": "OA, renorm.\\ prop.", "cv_old": "OA-CV (unbiased)",
             "cvbeta_r": "CV-$\\beta$~\\cite{goldwasser2024}", "mc_r": "Permutation MC~\\cite{castro2009}", "tmc_r": "TMC~\\cite{ghorbani2019}",
             "gtg_r": "GTG, $\\epsilon{=}10^{-3}$~\\cite{liu2022gtg}", "gtg01_r": "GTG, $\\epsilon{=}10^{-2}$", "kernel": "KernelSHAP~\\cite{covert2021}",
             "owen_r": "Owen~\\cite{okhrati2021owen,fedowen2025}", "regmc": "Reg.-adj.\\ MC~\\cite{witter2025}"}
    lines = []
    OMIT = ("tmc_r", "gtg01_r")   # shown in Tables S2-S4; never the strongest baseline in a column (asserted)
    for (g_, mk_, u_), b_ in best.items():
        assert u_ != "acc" or b_ not in OMIT, (g_, mk_, b_)
    for mth in TAB_METHODS[:12]:
        if mth in OMIT:
            continue
        cells = []
        for g in ("A", "B", "C"):
            for mk in ("pr", "cum"):
                key = f"tab_{g}_{mk}_acc_{mth.replace('_', '')}_5n"
                col = [RAW[(g, mk, "acc", m2)] for m2 in TAB_METHODS[:12] if (g, mk, "acc", m2) in RAW]
                if key not in K:
                    c = "--"
                elif col and RAW[(g, mk, "acc", mth)] == min(col):
                    c = f"\\textbf{{\\res{{{key}}}}}"
                else:
                    c = f"\\res{{{key}}}"
                cells.append(c)
        lines.append(names[mth] + " & " + " & ".join(cells) + " \\\\")
    with open(J("manuscript", "tab_heldout.tex"), "w") as ft:
        ft.write("% generated by code/r3/write_numbers_r3.py; cells are keys of numbers.tex\n")
        abl = []
        anames = {"calm_fitonly": "\\quad fit only", "calm_noshrink": "\\quad no shrinkage",
                  "calm_nosel": "\\quad no target/comb.", "cv_js": "\\quad OA-CV + JS"}
        for mth in ("calm_fitonly", "calm_noshrink", "calm_nosel", "cv_js"):
            abl.append(anames[mth] + " & " + " & ".join(f"\\res{{tab_{g}_{mk}_acc_{mth.replace('_', '')}_5n}}" for g in ("A", "B", "C") for mk in ("pr", "cum")) + " \\\\")
        ft.write(TAB_PRE + "\n".join(lines[:1]) + "\n\\midrule\n" + "\n".join(lines[1:]) + "\n\\midrule\n\\multicolumn{7}{@{}l}{\\emph{Ablations of CALM}}\\\\\n" + "\n".join(abl) + "\n" + TAB_POST + "\n")

# ---------------------------------------------------------------- time-matched view (an_time_ho.py)
TMF = J("results", "heldout", "time_matched.json")
SAMPLERS = ["cv_old", "cvbeta_r", "mc_r", "tmc_r", "gtg_r", "gtg01_r", "kernel", "owen_r", "regmc"]
if os.path.exists(TMF):
    TM = json.load(open(TMF))
    for g in ("B", "C100"):
        if g not in TM or "calm" not in TM[g]:
            continue
        gk = g.replace("100", "h")
        pts = TM[g]
        c = sorted(pts["calm"])  # [time, err] per budget in budget order 3n,5n,10n,20n
        put(f"tm_{gk}_calm5_t", f"{c[1][0]:.1f}", "sec:time", f"group {g}: mean server time per round of CALM at 5n (s)")
        put(f"tm_{gk}_calm5_e", f3(c[1][1]), "sec:time", f"group {g}: CALM per-round acc error at 5n")
        put(f"tm_{gk}_calm3_t", f"{c[0][0]:.1f}", "sec:time", f"group {g}: CALM time at 3n (s)")
        put(f"tm_{gk}_calm3_e", f3(c[0][1]), "sec:time", f"group {g}: CALM error at 3n")
        put(f"tm_{gk}_calm20_t", f"{c[3][0]:.1f}", "sec:time", f"group {g}: CALM time at 20n (s)")
        put(f"tm_{gk}_calm20_e", f3(c[3][1]), "sec:time", f"group {g}: CALM error at 20n")
        if "oa_renorm" in pts:
            o = pts["oa_renorm"][0]
            put(f"tm_{gk}_oa_t", f"{o[0]:.1f}", "sec:time", f"group {g}: renormalized OA time per round (s)")
            put(f"tm_{gk}_oa_e", f3(o[1]), "sec:time", f"group {g}: renormalized OA error")
        best = min((n_ for n_ in SAMPLERS if n_ in pts), key=lambda n_: sorted(pts[n_])[-1][1])
        b = sorted(pts[best])[-1]
        put(f"tm_{gk}_best20_name", best.replace("_", "\\_"), "sec:time", f"group {g}: sampling baseline with lowest error at 20n")
        put(f"tm_{gk}_best20_t", f"{b[0]:.1f}", "sec:time", f"group {g}: its time per round at 20n (s)")
        put(f"tm_{gk}_best20_e", f3(b[1]), "sec:time", f"group {g}: its error at 20n")
        put(f"tm_{gk}_speedup", f"{b[0] / c[1][0]:.1f}", "sec:time", f"group {g}: time of best sampler at 20n / time of CALM at 5n")
    if "teval_B_ms" in TM:
        put("tm_B_teval_ms", f"{TM['teval_B_ms']:.0f}", "sec:time", "ResNet-18: mean time of one coalition evaluation (aggregate + forward on 1,000 validation images, RTX 4090), ms")
    if "overhead" in TM:
        for g, v in TM["overhead"].items():
            put(f"tm_{g}_overhead", f"{v:.2f}", "sec:time", f"mean server-side overhead of CALM per round excluding model evaluations (s), group {g}")

# ---------------------------------------------------------------- federation facts (held-out tables)
accs = {}
for f in sorted(glob.glob(J("results", "heldout", "tables", "lgK_*[0-9a-f].npz"))):
    d = np.load(f, allow_pickle=True)
    if "test_acc" not in d.files:
        continue
    ds = os.path.basename(f).split("_")[1]
    ds = "cifar10r18" if "_r18m_" in f else ds
    accs.setdefault(ds, []).append(100 * float(d["test_acc"][-1]))
for ds, v in accs.items():
    put(f"ho_acc_{ds}", f"{np.mean(v):.1f}", "setup", f"mean final global test accuracy (2,000 test examples) over {len(v)} held-out n=10 federations, last simulated round")
if "cifar10r18" in accs:
    put("r18_acc", f"{np.mean(accs['cifar10r18']):.1f}", "setup", "ResNet-18 held-out federations, mean test accuracy after round 40")
if "tab_A_pr_acc_mcr_5n" in K:
    put("ho10_mc_acc_5n", K["tab_A_pr_acc_mcr_5n"][0], "intro", "= tab_A_pr_acc_mcr_5n (permutation MC, group A, per-round, B=5n)")
FR = J("results", "heldout", "fr.json")
if os.path.exists(FR):
    F = json.load(open(FR))
    for m in ("calm", "oa_renorm", "oa_prop", "cv_old", "mc_r"):
        if m in F["err"].get("freerider", {}):
            put(f"fr_err_{m.replace('_', '')}", f3(F["err"]["freerider"][m]), "results", "free-rider per-round abs. error / ||phi||, group A mixed, B=5n")
            put(f"noisy_err_{m.replace('_', '')}", f3(F["err"]["noisy"][m]), "results", "noisy-label clients, same")
            put(f"fr_cumneg_{m.replace('_', '')}", f"{100 * F['fr_cum_nonpos'][m]:.0f}", "results", "% of (federation, repetition) where the free-rider's cumulative estimated value <= 0")
    put("fr_nfed", str(F["n_fed"]), "results", "mixed group-A federations")
    put("fr_pos", str(F["exact_fr_cum_pos_count"]), "discussion", "free-riders (one per mixed group-A federation) with positive exact cumulative SV (accuracy utility, valued rounds)")
    put("fr_total", str(F["n_freeriders"]), "discussion", "number of free-riders in mixed group-A federations")
    put("fr_exact_cumneg", f"{100 * F['exact_fr_cum_nonpos']:.0f}", "results", "% of mixed federations where the exact cumulative free-rider value <= 0")


# ---------------------------------------------------------------- secondary breakdowns (pre-specified as secondary in prespec_r3.md)
import sys as _sys
_sys.path.insert(0, J("code", "r3"))
from an_confirm import fed_errors as _fe
BASE12 = ["oa_renorm", "oa_prop", "cv_old", "cvbeta_r", "mc_r", "tmc_r", "gtg_r", "gtg01_r", "kernel", "owen_r", "regmc"]
_cells = {}
for f in sorted(glob.glob(J("results", "heldout", "bench", "lgK_*.json"))):
    p_ = os.path.basename(f).split("_"); r18 = p_[2] == "r18m"
    _cells.setdefault(("B" if r18 else "A", p_[1] + ("r18" if r18 else ""), p_[3] if r18 else p_[2], 10), []).append(f)
for f in sorted(glob.glob(J("results", "heldout", "live", "live_*.json"))):
    p_ = os.path.basename(f).split("_")
    _cells.setdefault(("C", p_[1], p_[2], int(p_[3][1:])), []).append(f)
_pr = {f: _fe(f)[2] for fs_ in _cells.values() for f in fs_}
def _cellmean(files, u, m, bf):
    key = (u, m, 0 if m in FIXEDM else bf)
    return float(np.mean([np.mean(_pr[f][key]) for f in files]))
for u in ("acc", "loss"):
    for bf in (3, 5, 10, 20):
        wins = 0
        for c_, files in _cells.items():
            cm = _cellmean(files, u, "calm", bf)
            if all(cm < _cellmean(files, u, b, bf) for b in BASE12):
                wins += 1
        put(f"cells_calmbest_{u}_{bf}n", str(wins), "results", f"(group, dataset, scenario, n) cells where CALM has the lowest per-round {u} error among CALM + 11 baselines, B={bf}n")
put("cells_total", str(len(_cells)), "results", "number of (group, dataset, scenario, n) cells (12 A + 2 B + 4 C)")
for nn in (50, 100):
    files = sum([v for k, v in _cells.items() if k[0] == "C" and k[3] == nn], [])
    for m in ("calm", "oa_renorm", "calm_fitonly"):
        for u in ("acc", "loss"):
            put(f"hoC{nn}_{m.replace('_', '')}_{u}_5n", f3(float(np.mean([np.mean(_pr[f][(u, m, 0 if m in FIXEDM else 5)]) for f in files]))),
                "results", f"group C n={nn} only ({len(files)} federations), per-round {u}, B=5n")
files = sum([v for k, v in _cells.items() if k[1] == "svhn" and k[0] == "A"], [])
for m in ("calm", "oa_renorm"):
    put(f"hoAsvhn_{m.replace('_', '')}_acc_5n", f3(float(np.mean([np.mean(_pr[f][("acc", m, 0 if m in FIXEDM else 5)]) for f in files]))),
        "results", f"group A SVHN only ({len(files)} federations), per-round acc, B=5n")


# ablation summaries (from the table keys above)
if "tab_A_pr_acc_calmnoshrink_3n" in K:
    fl = lambda k: float(K[k][0])
    put("abl_noshrink_factor_max", f"{max(fl(f'tab_{g}_pr_acc_calmnoshrink_3n') / fl(f'tab_{g}_pr_acc_calm_3n') for g in 'ABC'):.1f}",
        "sec:abl", "max over groups of (no-shrink CALM error / CALM error) at 3n, per-round acc")
    put("abl_C_absdiff_max", f"{max(abs(fl(f'tab_C_pr_acc_calm_{b}n') - fl('tab_C_pr_acc_calmfitonly_5n')) for b in (3, 5, 10, 20)):.3f}",
        "sec:abl", "group C: max over budgets of |CALM - fit-only| per-round acc error")

# post-hoc comparisons, predictive check, CV-beta diagnosis, data availability, steady-state gas
exec(open(J("code", "r4", "numbers_r4_part.py")).read())
exec(open(J("code", "r4", "numbers_r5_part.py")).read())
exec(open(J("code", "r5", "numbers_r6_part.py")).read())

with open(J("manuscript", "numbers.tex"), "w") as fo:
    fo.write("% Single source of numbers (Round 3), written by code/r3/write_numbers_r3.py. Do not edit by hand.\n")
    for k in sorted(K):
        v, w, p = K[k]
        fo.write(f"\\defres{{{k}}}{{{v}}} % [{w}] {p}\n")
print(len(K), "keys")
