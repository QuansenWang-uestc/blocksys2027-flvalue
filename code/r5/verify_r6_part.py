# Independent checks of the round-6 keys (fit-only framing and gas, all-coalition fit); executed by
# code/r3/verify_numbers_r3.py after verify_r5_part.py. Recomputes from the raw files without importing an_lsall.py.
_tv6 = lambda k: float(NUM[k].replace("{,}", ""))
_h6 = json.load(open(os.path.join(HO, "posthoc_r4", "an_r4_ho.json")))["groups"]["C"]["h2h"]["per_round|acc|fitonly_vs_oa_renorm"]
cmp("phC_red_fvoa_acc", round(100 * (1 - _h6["ratio"])), str)
claims.append(("fit only beats renormalized OA in group C in every federation with CI below 1 (post hoc)", _h6["wins"] == _h6["n"] and _h6["ci95"][1] < 1))
_f6 = {r["n"]: r for r in json.load(open(os.path.join(ROOT, "results", "chain", "gas_fitonly.json")))["runs"]}
_d6 = {r["n"]: r for r in json.load(open(os.path.join(ROOT, "results", "chain", "gas_dispute.json")))["runs"]}
for n_ in (50, 100):
    cmp(f"fo_agg_mil_{n_}", _f6[n_]["fraud_gas"]["aggregate"] / 1e6, lambda x: f"{x:.2f}")
    cmp(f"dsp_aggmil_{n_}", _d6[n_]["fraud_gas"]["aggregate"] / 1e6, lambda x: f"{x:.2f}")
    claims.append((f"fit-only round n={n_}: T=0, honest checks revert, mirror equals chain, wrong values proven",
                   _f6[n_]["T"] == 0 and all(_f6[n_]["honest_reverts"].values()) and _f6[n_]["mirror_equals_onchain"] and _f6[n_]["fraud_gas"]["aggregate"] > 0))
    claims.append((f"fit-only n={n_}: published data within 1% of the 5n round (bit maps + statistics)",
                   abs((_f6[n_]["bitmap_bytes_total"] + _f6[n_]["stats_bytes"]) / (_d6[n_]["bitmap_bytes_total"] + _d6[n_]["stats_bytes"]) - 1) < 0.01))
    claims.append((f"n={n_}: 5n evaluations buy about three residual permutations", (5 * n_ - (2 * n_ + 2)) // (n_ - 3) == 3))
# all-coalition fit (POST HOC): per-federation mean over rounds of the mean over reps of the relative error
_L6g = {"A": sorted(f for f in glob.glob(os.path.join(HO, "posthoc_r6", "ls_lgK_*.json")) if "r18m" not in f),
        "B": sorted(glob.glob(os.path.join(HO, "posthoc_r6", "ls_lgK_cifar10_r18m_*.json")))}
if _L6g["A"] and "lsA_acc_5n" in NUM:
    _rng6 = np.random.default_rng(1); _E6 = {}
    for g, files in _L6g.items():
        for u in ("acc", "loss"):
            for B, bf in ((30, 3), (50, 5), (100, 10), (200, 20)):
                c, l = [], []
                for f in files:
                    ec, el = [], []
                    for r in json.load(open(f)):
                        if r["utility"] != u:
                            continue
                        ph = np.array(r["exact"])
                        for name, acc in (("calm", ec), ("calm_lsall", el)):
                            acc.append(np.mean([np.linalg.norm(np.array(v[0]) - ph) / np.linalg.norm(ph) for k, v in r["est"].items() if k.startswith(f"{name}|{B}|")]))
                    c.append(np.mean(ec)); l.append(np.mean(el))
                c, l = np.array(c), np.array(l); _E6[(g, u, bf)] = (c, l)
                cmp(f"ls{g}_{u}_{bf}n", l.mean(), lambda x: f"{x:.3f}")
                cmp(f"ls{g}_ratio_{u}_{bf}n", c.mean() / l.mean(), lambda x: f"{x:.2f}")
                cmp(f"ls{g}_wins_{u}_{bf}n", (int((c < l).sum()), len(files)), lambda x: f"{x[0]}/{x[1]}")
        claims.append((f"group {g}: rerun CALM 5n acc equals the confirmatory value", f"{_E6[(g, 'acc', 5)][0].mean():.3f}" == NUM[f"ho{g}_calm_acc_5n"]))
        claims.append((f"group {g}: fit all is less accurate than CALM at 5n (acc)", _E6[(g, "acc", 5)][1].mean() > _E6[(g, "acc", 5)][0].mean()))
    # CALM / best other at 5n: the larger of CALM/fit-all and the r4 best-new ratio
    for g in ("A", "B", "C"):
        H = json.load(open(os.path.join(HO, "posthoc_r4", "an_r4_ho.json")))["groups"][g]["h2h"]
        rb = H[f"per_round|acc|5|calm_vs_{H['per_round|acc|5|best_new']}"]; rat, ci = rb["ratio"], rb["ci95"]
        if g in _L6g:
            c, l = _E6[(g, "acc", 5)]
            if c.mean() / l.mean() > rat:
                rat = c.mean() / l.mean()
                bs = [c[i].mean() / l[i].mean() for i in (_rng6.integers(0, len(c), len(c)) for _ in range(10000))]
                ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
                claims.append((f"group {g}: reported CI of CALM / fit all within 0.02 of an independent bootstrap",
                               all(abs(a - b) <= 0.02 for a, b in zip(ci, map(float, NUM[f"bo{g}_ci_acc_5n"].strip("[]").split(","))))))
            else:
                cmp(f"bo{g}_ci_acc_5n", ci, lambda x: f"[{x[0]:.2f}, {x[1]:.2f}]")
        else:
            cmp(f"bo{g}_ci_acc_5n", ci, lambda x: f"[{x[0]:.2f}, {x[1]:.2f}]")
        cmp(f"bo{g}_ratio_acc_5n", rat, lambda x: f"{x:.2f}")
    claims.append(("post hoc: CALM below the best other estimator in every group; CI below 1 in A and C, not in B (text scopes it)",
                   all(_tv6(f"bo{g}_ratio_acc_5n") < 1 for g in "ABC") and float(NUM["boA_ci_acc_5n"].strip("[]").split(",")[1]) < 1
                   and float(NUM["boC_ci_acc_5n"].strip("[]").split(",")[1]) < 1 and float(NUM["boB_ci_acc_5n"].strip("[]").split(",")[1]) >= 1))
for n_ in (50, 100):
    cmp(f"fo_post_{n_}", _f6[n_]["post_estimate"], gi)
if _L6g["A"] and "lsA_acc_5n" in NUM:
    claims.append(("supplement: fit all above CALM at every budget in groups A and B (acc)",
                   all(_E6[(g, "acc", bf)][1].mean() > _E6[(g, "acc", bf)][0].mean() for g in "AB" for bf in (3, 5, 10, 20))))
