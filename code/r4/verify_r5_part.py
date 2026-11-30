# Independent checks of the dispute, beacon, settlement-metric and ridge keys; executed by code/r3/verify_numbers_r3.py
# (uses its cmp/NUM/claims/tv/gi). Recomputes the metrics from the raw bench/live files without importing metrics_r5.py.
import math as _m5
_gv = lambda k: float(NUM[k].replace("{,}", ""))
_dj5 = json.load(open(os.path.join(ROOT, "results", "chain", "gas_dispute.json")))
for r in _dj5["runs"]:
    n_ = r["n"]; fg = r["fraud_gas"]
    cmp(f"dsp_post_{n_}", r["post_estimate"], gi); cmp(f"dsp_agg_{n_}", fg["aggregate"], gi); cmp(f"dsp_fit_{n_}", fg["fit"], gi)
    cmp(f"dsp_budget_{n_}", fg["budget"], gi); cmp(f"dsp_max_{n_}", max(fg.values()), gi); cmp(f"dsp_maxmil_{n_}", max(fg.values()) / 1e6, lambda x: f"{x:.1f}")
    cmp(f"dsp_stats_mb_{n_}", r["stats_bytes"] / 1e6, lambda x: f"{x:.1f}")
    claims.append((f"dispute n={n_}: all honest challenges revert, integer mirror equals on-chain aggregation", all(r["honest_reverts"].values()) and r["mirror_equals_onchain"]))
    claims.append((f"dispute n={n_}: every value-dispute proof fits in a 30M-gas block", max(fg.values()) < 30_000_000))
_r = [r for r in _dj5["runs"] if r["n"] == 10][0]
cmp("dsp_maxdiff_10", _m5.ceil(_r["max_abs_diff_vs_float_calm"] * 1e7) / 10, lambda x: f"{x:.1f}")
cmp("dsp_reldiff_10", _m5.ceil(_r["rel_diff_vs_float_calm"] * 1000) / 10, lambda x: f"{x:.1f}")
claims.append(("dispute n=10: T equals cv2's T; tampered leaf passes aggregate and node checks; voided round cannot finalize; honest fit has 0 violations",
               _r["T"] == _r["T_cv2"] and _r["tampered_leaf_passes_aggregate_and_node"] and _r["voided_round_cannot_finalize"] and _r["fit_honest_violations"] == 0))
claims.append(("contract below the EIP-170 size limit", _dj5["runtime_bytes"] < 24576))
for r in json.load(open(os.path.join(ROOT, "results", "chain", "gas_steady.json")))["runs"]:
    b = r["beacon_rounds"][2]
    cmp(f"gas_round_beacon_{r['n']}", b["total"], gi); cmp(f"gas_round_beacon_mil_{r['n']}", b["total"] / 1e6, lambda x: f"{x:.2f}")
    claims.append((f"beacon round n={r['n']} cheaper than nonce round", b["total"] < r["rounds"][2]["total"]))

# settlement metrics, recomputed
def _load5(p):
    D = json.load(open(p))
    if isinstance(D, list):
        return D, False, [str(k) for k in np.load(os.path.join(HO, "tables", os.path.basename(p)[:-5] + ".npz"))["kind"]]
    return D["rows"], True, D["kind"]


def _rk(x):
    # average ranks of ties (pairwise counting, independent of metrics_r5.py)
    x = np.asarray(x); return np.array([np.sum(x < v) + (np.sum(x == v) - 1) / 2.0 for v in x])


_GR5 = {"A": sorted(f for f in glob.glob(os.path.join(HO, "bench", "lgK_*.json")) if "r18m" not in f),
        "B": sorted(glob.glob(os.path.join(HO, "bench", "lgK_cifar10_r18m_*.json"))), "C": sorted(glob.glob(os.path.join(HO, "live", "live_*.json")))}
_rng5 = np.random.default_rng(0)
for g, files in _GR5.items():
    per = {}; bias = {"calm": {}, "oa_renorm": {}}; worst = {"calm": [], "oa_renorm": []}
    for p in files:
        recs, live, kind = _load5(p)
        for u in ("acc", "loss"):
            Rs = sorted([x for x in recs if x["utility"] == u], key=lambda x: x["round"])
            n = len(kind)
            for meth, bk in (("calm", 5 * n), ("oa_renorm", 0)):
                reps = sorted({k.split("|")[2] for x in Rs for k in x["est"] if k.split("|")[0] == meth and k.split("|")[1] == str(bk)})
                acc_ = {"med": [], "pool": [], "moved": [], "rho": []}; cums = []
                for rep in reps:
                    rr = []; num = den = mv = mvd = 0.0; rho = []; cum = np.zeros(n)
                    for x in Rs:
                        f_ = np.array(x["ref"] if live else x["exact"]); v_ = float(np.sum(x["ref_var"])) if live else 0.0
                        e_ = np.array(x["est"][f"{meth}|{bk}|{rep}"][0]); d_ = e_ - f_
                        rr.append(_m5.sqrt(max(d_ @ d_ - v_, 0) / max(f_ @ f_ - v_, 1e-30))); num += d_ @ d_ - v_; den += f_ @ f_ - v_
                        mv += 0.5 * np.abs(d_).sum(); mvd += np.abs(f_).sum(); rho.append(np.corrcoef(_rk(e_), _rk(f_))[0, 1]); cum += d_
                    acc_["med"].append(np.median(rr)); acc_["pool"].append(_m5.sqrt(max(num, 0) / den)); acc_["moved"].append(mv / mvd); acc_["rho"].append(np.mean(rho))
                    cums.append(cum / mvd)
                for k_, v_ in acc_.items():
                    per.setdefault((u, meth, k_), []).append(float(np.mean(v_)))
                if u == "acc":
                    c_ = np.mean(cums, 0); worst[meth].append(float(np.max(np.abs(c_))))
                    for i, t_ in enumerate(kind):
                        bias[meth].setdefault(str(t_), []).append(float(c_[i]))
    for u in ("acc", "loss"):
        for k_, order in (("per_round_mean", None), ("med", 1), ("pool", 2), ("moved", 3), ("rho", 4)):
            if k_ == "per_round_mean":
                a = None
            else:
                a = np.array(per[(u, "calm", k_)]); b = np.array(per[(u, "oa_renorm", k_)])
                cmp(f"mt{g}_{k_}_calm_{u}", a.mean(), lambda x: f"{x:.3f}"); cmp(f"mt{g}_{k_}_oa_{u}", b.mean(), lambda x: f"{x:.3f}")
                cmp(f"mt{g}_{k_}_ratio_{u}", a.mean() / b.mean(), lambda x: f"{x:.2f}")
                cmp(f"mt{g}_{k_}_wins_{u}", f"{int(np.sum(a > b if k_ == 'rho' else a < b))}/{len(a)}", str)
            nf = len(files)
            bs = []
            for _ in range(10000):
                ix = _rng5.integers(0, nf, nf)
                if a is not None:
                    bs.append(a[ix].mean() / b[ix].mean())
            if a is not None:
                cmp(f"mt{g}_{k_}_hi_{u}", float(np.percentile(bs, 97.5)), lambda x: f"{x:.2f}")
                if k_ != "rho":
                    claims.append((f"metrics {g} {u} {k_}: CALM below OA, CI upper end below 1", a.mean() < b.mean() and np.percentile(bs, 97.5) < 1))
    for meth, s in (("calm", "calm"), ("oa_renorm", "oa")):
        for t_, v_ in bias[meth].items():
            cmp(f"bt{g}_{t_}_{s}", 100 * np.mean(v_), lambda x: f"{x:.1f}")
        cmp(f"bt{g}_worst_{s}", 100 * np.mean(worst[meth]), lambda x: f"{x:.1f}")
    claims.append((f"bias {g}: CALM's worst client error below OA's", np.mean(worst["calm"]) < np.mean(worst["oa_renorm"])))
# carry-forward and reference error, recomputed
for g, files in _GR5.items():
    for u in ("acc", "loss"):
        cf, se = [], []
        for p in files:
            recs, live, kind = _load5(p); n = len(kind)
            Rs = sorted([x for x in recs if x["utility"] == u], key=lambda x: x["round"])
            F_ = [np.array(x["ref"] if live else x["exact"]) for x in Rs]; V_ = [float(np.sum(x["ref_var"])) if live else 0.0 for x in Rs]
            e1 = []
            for t in range(1, len(F_)):
                d_ = F_[t - 1] + (F_[t].sum() - F_[t - 1].sum()) / n - F_[t]
                e1.append(_m5.sqrt(max(d_ @ d_ - V_[t] - V_[t - 1], 0) / max(F_[t] @ F_[t] - V_[t], 1e-30)))
            cf.append(np.mean(e1))
            if live:
                se.append([_m5.sqrt(v) / np.linalg.norm(f) for f, v in zip(F_, V_)])
        cmp(f"cf{g}_{u}", float(np.mean(cf)), lambda x: f"{x:.2f}")
        claims.append((f"carry-forward {g} {u}: error above renormalized OA's", np.mean(cf) > tv(f"mt{g}_med_oa_{u}") if f"mt{g}_med_oa_{u}" in NUM else True))
        if se:
            cmp(f"refseC_{u}_mean", float(np.mean([np.mean(s_) for s_ in se])), lambda x: f"{x:.3f}"); cmp(f"refseC_{u}_max", float(np.max([np.max(s_) for s_ in se])), lambda x: f"{x:.3f}")
# budget curve of group C and the extrapolation
_CF5 = json.load(open(os.path.join(HO, "confirm.json")))["groups"]["C"]["table"]
for u in ("acc", "loss"):
    for bf in (3, 20):
        cmp(f"bcC_ns_{u}_{bf}n", _CF5[f"{u}|calm_noshrink|{bf}"]["per_round_mean"], lambda x: f"{x:.3f}")
        cmp(f"bcC_calm_{u}_{bf}n", _CF5[f"{u}|calm|{bf}"]["per_round_mean"], lambda x: f"{x:.3f}")
    cmp(f"bcC_cross_{u}", _m5.ceil(20 * (_CF5[f"{u}|calm_noshrink|20"]["per_round_mean"] / _CF5[f"{u}|calm|20"]["per_round_mean"]) ** 2 / 5) * 5, str)
    claims.append((f"C {u}: unbiased variant falls with budget but stays above CALM up to 20n",
                   all(_CF5[f"{u}|calm_noshrink|{a}"]["per_round_mean"] > _CF5[f"{u}|calm_noshrink|{b}"]["per_round_mean"] for a, b in ((3, 5), (5, 10), (10, 20))) and
                   all(_CF5[f"{u}|calm_noshrink|{b}"]["per_round_mean"] > _CF5[f"{u}|calm|{b}"]["per_round_mean"] for b in (3, 5, 10, 20))))
# predictive check by model
_PC5 = json.load(open(os.path.join(HO, "posthoc_r4", "predcheck_ho.json")))
for g, sel in (("A", lambda f: "r18m" not in f), ("B", lambda f: "r18m" in f)):
    S_ = [p for p in _PC5 if sel(p["file"])]
    for nm, s in (("calm", "calm"), ("sccurv", "sccurv"), ("oa", "oa")):
        cmp(f"predlossabs{g}_{s}", float(np.mean([p["abs"]["loss"][nm]["pooled"] for p in S_])), lambda x: f"{x:.3f}")
claims.append(("pred B: logit fit predicts CE of unseen coalitions better than the utility form", tv("predlossabsB_calm") < tv("predlossabsB_sccurv")))
# ridge sensitivity: group means from the per-file errors
_L5 = json.load(open(os.path.join(HO, "posthoc_r5", "lam_r5.json")))
_gm = {}
for g, sel in (("A", lambda f: "r18m" not in f), ("B", lambda f: "r18m" in f)):
    S_ = [r for r in _L5["files"] if sel(r["file"])]
    for k in S_[0]["err"]:
        _gm[(g, k)] = float(np.mean([np.mean(r["err"][k]) for r in S_]))
    for u in ("acc", "loss"):
        cmp(f"lam{g}_{u}_6", _gm[(g, f"{u}|1e-06")], lambda x: f"{x:.3f}"); cmp(f"lam{g}_{u}_2", _gm[(g, f"{u}|0.01")], lambda x: f"{x:.3f}")
cmp("lam_dmax", _m5.ceil(max(abs(_gm[(g, f"{u}|{l}")] - _gm[(g, f"{u}|1e-06")]) for g in "AB" for u in ("acc", "loss") for l in ("1e-08", "0.0001")) * 1000) / 1000, lambda x: f"{x:.3f}")
claims.append(("ridge 1e-2 hurts group A and helps group B (accuracy)", _gm[("A", "acc|0.01")] > _gm[("A", "acc|1e-06")] and _gm[("B", "acc|0.01")] < _gm[("B", "acc|1e-06")]))
cmp("exact_min_B", 1024 * tv("tm_B_teval_ms") / 60000, lambda x: f"{x:.1f}")
cmp("cf_min_acc", min(tv(f"cf{g}_acc") for g in "ABC"), lambda x: f"{x:.2f}"); cmp("cf_max_acc", max(tv(f"cf{g}_acc") for g in "ABC"), lambda x: f"{x:.2f}")
claims.append(("bias: type means within the stated bounds (CALM < OA bound)", tv("bt_absmax_calm") < tv("bt_absmax_oa") and
               all(abs(tv(k)) <= tv("bt_absmax_calm") for k in NUM if k.startswith("bt") and k.endswith("_calm") and "worst" not in k and "absmax" not in k) and
               any(abs(tv(k)) == tv("bt_absmax_calm") for k in NUM if k.startswith("bt") and k.endswith("_calm") and "worst" not in k and "absmax" not in k) and
               any(abs(tv(k)) == tv("bt_absmax_oa") for k in NUM if k.startswith("bt") and k.endswith("_oa") and "worst" not in k and "absmax" not in k)))
claims.append(("posthoc acc: CALM's group mean below the best other estimator at 5n in all groups", all(tv(f"ph{g}_bestnew_ratio_acc_5n") < 1 for g in "ABC")))
claims.append(("posthoc acc: UF fit below logit fit in every group", all(tv(f"ph{g}_sccurv_acc_0n") > tv(f"ph{g}_calmfitonly_acc_0n") for g in "ABC")))
claims.append(("posthoc acc: SVARM, LevSHAP, IPSS worse than renormalized OA at 5n in every group", all(min(tv(f"ph{g}_ssvarm_acc_5n"), tv(f"ph{g}_levshap_acc_5n"), tv(f"ph{g}_ipss_acc_5n")) > tv(f"tab_{g}_pr_acc_oarenorm_5n") for g in "ABC")))
claims.append(("settlement metrics acc: CALM better than OA on all five in every group", all(tv(f"mt{g}_{k}_calm_acc") < tv(f"mt{g}_{k}_oa_acc") for g in "ABC" for k in ("pool", "med", "moved")) and all(tv(f"mt{g}_rho_calm_acc") > tv(f"mt{g}_rho_oa_acc") for g in "ABC") and all(tv(f"bt{g}_worst_calm") < tv(f"bt{g}_worst_oa") for g in "ABC")))
claims.append(("largest value-dispute proof at n=100 is the largest fraud proof overall", _gv("dsp_max_100") >= _gv("gas_fraudcell_100") and _gv("dsp_max_100") >= _gv("gas_fraudperm_100")))
claims.append(("discussion: beacon round at n=100 below one million gas", _gv("gas_round_beacon_100") < 1e6 if "gas_round_beacon_100" in NUM else True))
