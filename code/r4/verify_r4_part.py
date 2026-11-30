# Independent checks of the post-hoc keys; executed by code/r3/verify_numbers_r3.py (uses its federation/cmp/NUM/claims/tv).
# Recomputes the POST-HOC keys directly from the raw rerun files, without importing an_r4.py / numbers_r4_part.py.
import math as _m
_P4 = os.path.join(HO, "posthoc_r4"); _PL = os.path.join(HO, "posthoc_r4_live")
_GR = {"A": [f for f in glob.glob(os.path.join(_P4, "lgK_*.json")) if "_r18m_" not in f],
       "B": glob.glob(os.path.join(_P4, "lgK_cifar10_r18m_*.json")), "C": glob.glob(os.path.join(_PL, "live_*.json"))}
_FIX4 = ("oa_renorm", "calm_fitonly", "sl", "loo_r", "ks_same", "ua_r", "sc_curv")
_SAMP4 = ["sl_res", "sl_calm", "sc_curv_res", "sc_curv_calm", "ssvarm", "levshap", "ipss", "cvbeta_reg"]
_PH = {}
for g, files in _GR.items():
    if not files:
        continue
    feds = [federation(f) for f in sorted(files)]
    keys = set().union(*[set(fd[0].keys()) for fd in feds])
    for (u, name, bf) in keys:
        vals = [fd[0][(u, name, bf)] for fd in feds if (u, name, bf) in fd[0]]
        if len(vals) != len(feds):
            continue
        _PH[(g, u, name, bf)] = np.array(vals)
        cmp(f"ph{g}_{name.replace('_', '')}_{u}_{bf}n", float(np.mean(vals)), lambda x: f"{x:.3f}")
        cv = [fd[1][(u, name, bf)] for fd in feds]
        cmp(f"ph{g}_cum_{name.replace('_', '')}_{u}_{bf}n", float(np.mean(cv)), lambda x: f"{x:.3f}")
    for u in ("acc", "loss"):
        for bf in (3, 5, 10, 20):
            if (g, u, "calm", bf) not in _PH:
                continue
            cands = {b: _PH[(g, u, b, bf)].mean() for b in _SAMP4 if (g, u, b, bf) in _PH}
            best = min(cands, key=cands.get)
            cmp(f"ph{g}_bestnew_{u}_{bf}n", best, lambda x: x.replace("_", "\\_"))
            r = _PH[(g, u, "calm", bf)].mean() / cands[best]
            cmp(f"ph{g}_bestnew_ratio_{u}_{bf}n", r, lambda x: f"{x:.2f}")
            cmp(f"ph{g}_bestnew_wins_{u}_{bf}n", (int(np.sum(_PH[(g, u, "calm", bf)] < _PH[(g, u, best, bf)])), len(_PH[(g, u, best, bf)])), lambda x: f"{x[0]}/{x[1]}")
            _nonuf = [b for b in _SAMP4 if b not in ("sc_curv_res", "sc_curv_calm") and (g, u, b, bf) in _PH]
            claims.append((f"posthoc {g} {u} {bf}n: CALM below every post-hoc sampler other than the utility-form variants",
                           all(_PH[(g, u, "calm", bf)].mean() < _PH[(g, u, b, bf)].mean() for b in _nonuf)))
            if r >= 1:
                claims.append((f"posthoc {g} {u} {bf}n: exception cell is a group-B cross-entropy cell won by a utility-form variant (as stated in 6.3)",
                               g == "B" and u == "loss" and best in ("sc_curv_res", "sc_curv_calm")))
            if bf == 5:
                for b in ("ssvarm", "levshap", "ipss"):
                    if (g, u, b, 5) in _PH:
                        claims.append((f"posthoc {g} {u} 5n: {b} less accurate than renormalized OA", _PH[(g, u, b, 5)].mean() > _PH[(g, u, "oa_renorm", 0)].mean()))
                if (g, u, "cvbeta_reg", 5) in _PH and g in "AB":
                    pass
        for u in ("acc", "loss"):
            for b in ("sl", "loo_r", "ua_r", "sc_curv", "oa_renorm"):
                if (g, u, b, 0) in _PH and (b, g, u) == ("sc_curv", "B", "loss"):
                    claims.append(("posthoc B loss: utility form below CALM's fit (the one exception stated in 6.3)", _PH[(g, u, "calm_fitonly", 0)].mean() > _PH[(g, u, b, 0)].mean()))
                elif (g, u, b, 0) in _PH:
                    claims.append((f"posthoc {g} {u}: fit-only below {b} (same evaluations)", _PH[(g, u, "calm_fitonly", 0)].mean() < _PH[(g, u, b, 0)].mean()))
if "ph_sl_over_fitonly_min" in NUM:
    cmp("ph_sl_over_fitonly_min", min(_PH[(g, u, "sl", 0)].mean() / _PH[(g, u, "calm_fitonly", 0)].mean() for g in "ABC" for u in ("acc", "loss") if (g, u, "sl", 0) in _PH), lambda x: str(int(np.floor(x))))
    _cells = [(g, u, bf) for g in "ABC" for u in ("acc", "loss") for bf in (3, 5, 10, 20) if (g, u, "calm", bf) in _PH]
    _below = sum(_PH[(g, u, "calm", bf)].mean() < min(_PH[(g, u, b, bf)].mean() for b in _SAMP4 if (g, u, b, bf) in _PH) for g, u, bf in _cells)
    cmp("ph_calm_below_all_cells", (_below, len(_cells)), lambda x: f"{x[0]}/{x[1]}")
    _rr = [_PH[(g, u, "calm", bf)].mean() / min(_PH[(g, u, b, bf)].mean() for b in _SAMP4 if (g, u, b, bf) in _PH) for g, u, bf in _cells]
    cmp("ph_bestnew_ratio_max", max(_rr), lambda x: f"{np.ceil(x * 100) / 100:.2f}")
    _w = [x for x in _rr if x < 1]; _e = [x for x in _rr if x >= 1]
    if _w:
        cmp("ph_win_ratio_max", max(_w), lambda x: f"{np.ceil(x * 100) / 100:.2f}")
    cmp("ph_exc_n", len(_e), str)
    if _e:
        cmp("ph_exc_ratio_min", min(_e), lambda x: f"{np.floor(x * 100) / 100:.2f}"); cmp("ph_exc_ratio_max", max(_e), lambda x: f"{np.ceil(x * 100) / 100:.2f}")
    for g in "AB":
        for u in ("acc", "loss"):
            pass
        claims.append((f"posthoc {g}: ridge CV-beta below pre-specified CV-beta at 5n (acc)", _PH[(g, "acc", "cvbeta_reg", 5)].mean() < tv(f"tab_{g}_pr_acc_cvbetar_5n")))
        claims.append((f"posthoc {g}: phi(s) from 2000 permutations is less accurate than exact phi(s) at 5n (acc), motivating exact settlement for n<=12",
                       _PH[(g, "acc", "calm_mcsur", 5)].mean() > _PH[(g, "acc", "calm", 5)].mean()))
# consistency of the rerun with the confirmation (CALM / fit-only / OA estimates)
_mx = 0.0
for f in glob.glob(os.path.join(_P4, "lgK_*.json")):
    A_ = json.load(open(f)); C_ = {(r["round"], r["utility"]): r for r in json.load(open(os.path.join(HO, "bench", os.path.basename(f))))}
    for r in A_:
        for k, v in r["est"].items():
            if k.split("|")[0] in ("calm", "calm_fitonly", "oa_renorm"):
                _mx = max(_mx, float(np.max(np.abs(np.asarray(v[0]) - np.asarray(C_[(r["round"], r["utility"])]["est"][k][0])))))
def _sci_up(x):
    """upper bound for 'to within x': mantissa rounded up, typeset as m x 10^e"""
    import math
    if x == 0:
        return "0"
    e = math.floor(math.log10(x)); m = math.ceil(x / 10 ** e - 1e-12)
    if m == 10:
        m, e = 1, e + 1
    return f"${m}\\times10^{{{e}}}$"
cmp("ph_calm_maxdiff", _mx, _sci_up)
# predictive check (raw predcheck JSONs)
for tag, path in (("dev", os.path.join(ROOT, "results", "r4dev", "predcheck_dev.json")), ("ho", os.path.join(_P4, "predcheck_ho.json"))):
    if not os.path.exists(path):
        continue
    D_ = json.load(open(path))
    subs = {"": D_} if tag == "dev" else {"": D_, "A": [r for r in D_ if "r18m" not in r["file"]], "B": [r for r in D_ if "r18m" in r["file"]]}
    for sk, Rs in subs.items():
        for nm in ("calm", "calm_orac", "full2_orac"):
            for agg in ("pooled", "mid"):
                v = float(np.mean([r["logitR2"][nm][agg] for r in Rs]))
                cmp(f"pred_{tag}{sk}_R2{nm.replace('_', '')}{agg}", v, lambda x: f"{100 * x:.0f}")
        for nm in ("oa", "calm", "sc2add"):
            for agg in ("pooled", "mid"):
                cmp(f"pred_{tag}{sk}_absacc{nm}{agg}", float(np.mean([r["abs"]["acc"][nm][agg] for r in Rs])), lambda x: f"{x:.4f}")
        claims.append((f"pred {tag}{sk}: R2 full2 oracle > R2 restricted oracle > R2 deployable > 0",
                       all(np.mean([r["logitR2"]["full2_orac"]["pooled"] for r in Rs]) > np.mean([r["logitR2"]["calm_orac"]["pooled"] for r in Rs]) >
                           np.mean([r["logitR2"]["calm"]["pooled"] for r in Rs]) > 0 for _ in [0])))
# CV-beta diagnosis (raw JSON written by diag_cvbeta.py)
_dj = os.path.join(ROOT, "results", "r4dev", "diag_cvbeta_dev.json")
if os.path.exists(_dj):
    for B_, o in json.load(open(_dj)).items():
        bf = int(B_) // 10
        cmp(f"cvb_T_{bf}n", o["T_mean"], lambda x: f"{x:.1f}"); cmp(f"cvb_orig_mean_{bf}n", o["orig_mean"], lambda x: f"{x:.2f}")
        cmp(f"cvb_reg_mean_{bf}n", o["reg_mean"], lambda x: f"{x:.2f}")
# data availability arithmetic and steady-state gas
_dsj = {r["n"]: r for r in json.load(open(os.path.join(ROOT, "results", "chain", "gas_dispute.json")))["runs"]}
for n_ in (10, 50, 100):
    rows = 1000 * (1 + 8 * n_ * 10); loo = 1000 * 4 * (n_ + 1) * 10; tr = 2 * (1023 if n_ == 10 else (2000 + _dsj[n_]["T"]) * n_) * 1000 / 8
    st = _dsj[n_]["stats_bytes"]
    cmp(f"da_rows_mb_{n_}", rows / 1e6, lambda x: f"{x:.1f}"); cmp(f"da_trace_mb_{n_}", tr / 1e6, (lambda x: f"{x:.2f}") if n_ == 10 else (lambda x: f"{x:.1f}"))
    cmp(f"da_loo_mb_{n_}", loo / 1e6, lambda x: f"{x:.1f}")
    cmp(f"da_total_mb_{n_}", (rows + loo + tr + st) / 1e6, lambda x: f"{x:.1f}"); cmp(f"da_blobs_{n_}", _m.ceil((rows + loo + tr + st) / 131072), str)
_gs = os.path.join(ROOT, "results", "chain", "gas_steady.json")
if os.path.exists(_gs):
    for r in json.load(open(_gs))["runs"]:
        st = r["rounds"][2]
        cmp(f"gas_fin_steady_{r['n']}", st["finalize"], gi); cmp(f"gas_round_steady_mil_{r['n']}", st["total"] / 1e6, lambda x: f"{x:.1f}")
        claims.append((f"gas n={r['n']}: later-round finalize cheaper than first-round finalize", st["finalize"] < r["rounds"][0]["finalize"]))
if "hoB_wins_acc_5n" in NUM:
    w_, n_ = map(int, NUM["hoB_wins_acc_5n"].split("/"))
    cmp("hoB_sign_p", sum(_m.comb(n_, k) for k in range(w_, n_ + 1)) / 2 ** n_, lambda x: f"{x:.2f}")
# group C rerun reproduces the confirmatory live estimates exactly (text: "exactly in group C")
_mxC = 0.0; _nC = 0
for f in glob.glob(os.path.join(ROOT, "results", "heldout", "posthoc_r4_live", "live_*.json")):
    A_ = json.load(open(f)); ref = json.load(open(os.path.join(HO, "live", os.path.basename(f))))
    Rr = {(r["round"], r["utility"]): r for r in ref["rows"]}
    for r in A_["rows"]:
        for k, v in r["est"].items():
            if k.split("|")[0] in ("calm", "calm_fitonly", "oa_renorm") and k in Rr[(r["round"], r["utility"])]["est"]:
                _mxC = max(_mxC, float(np.max(np.abs(np.array(v[0]) - np.array(Rr[(r["round"], r["utility"])]["est"][k][0]))))); _nC += 1
claims.append((f"posthoc C: rerun reproduces confirmatory CALM/fit-only/OA estimates exactly ({_nC} vectors)", _nC > 0 and _mxC == 0.0))
