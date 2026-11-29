"""Single writer of manuscript/numbers.tex. Every value is computed from result files in this folder.
Run: /home/zyc/auto/research/_shared/venv/bin/python code/write_numbers.py"""
import json, os, glob, re, datetime, numpy as np
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "manuscript", "numbers.tex")
lines = []


NUMS = {}


def put(key, value, where, prov):
    NUMS[key] = value
    lines.append(f"\\defres{{{key}}}{{{value}}}  % [{where}] {prov}")


def sci(x, d=1):
    """LaTeX scientific notation, e.g. 1.2\\times10^{-7}."""
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x)))); return f"{x / 10**e:.{d}f}\\times10^{{{e}}}"


def gas_fmt(x):
    return f"{int(round(x)):,}".replace(",", "{,}")


# ---------------------------------------------------------------- on-chain gas
g = json.load(open(os.path.join(RES, "chain", "gas.json")))
P = "results/chain/gas.json from code/chain/gas.py (py-evm via eth-tester, synthetic values; revert test)"
put("solc_version", g["solc"], "Sec.5", P)
assert g["unbalanced_reverts"] is True
GR = json.load(open(os.path.join(RES, "chain", "gas_real.json")))
PG = "results/chain/gas_real.json from code/chain/gas_real.py (py-evm via eth-tester; settles real CV-Shapley estimates)"
put("evm_fork", GR["runs"][0]["evm_fork"].replace("VM", ""), "Sec.5", PG)
put("gas_deploy", gas_fmt(GR["runs"][0]["deploy_gas"]), "Tab.gas caption", PG)
assert sorted(r["n"] for r in GR["runs"]) == [10, 50, 100], [r["n"] for r in GR["runs"]]
for run in GR["runs"]:
    n = run["n"]; rs = run["rounds"]; assert run["credit_matches"]
    pr = PG + f"; source {run['source']}; {len(rs)} settled rounds; warm = mean over rounds 2..{len(rs)}"
    put(f"gas_settle_cold_{n}", gas_fmt(rs[0]["settle_direct"]), "Tab.gas", pr)
    put(f"gas_settle_warm_{n}", gas_fmt(np.mean([r["settle_direct"] for r in rs[1:]])), "Tab.gas", pr)
    put(f"gas_commit_{n}", gas_fmt(np.mean([r["commit"] for r in rs])), "Tab.gas", pr)
    put(f"gas_root_{n}", gas_fmt(np.mean([r["root"] for r in rs[1:]])), "Tab.gas", pr)
    put(f"gas_claim_mean_{n}", gas_fmt(np.mean([r["claim_mean"] for r in rs[1:]])), "Tab.gas/Sec.5", pr + "; mean claim per client")
    put(f"gas_rounds_{n}", str(len(rs)), "Tab.gas caption", pr)
    put(f"gas_neg_pct_{n}", f"{100 * np.mean([r['n_negative'] for r in rs]) / n:.0f}", "Sec.5", pr + "; percent of settled per-round values that are negative")
    if n == 10:
        put("gas_total_10", gas_fmt(sum(r["commit"] + r["settle_direct"] for r in rs)), "Sec.5", pr + "; commit+settle summed over all rounds of one 20-round training")
        put("gas_perclient_warm_10", gas_fmt(np.mean([r["settle_direct"] for r in rs[1:]]) / n), "Sec.5", pr)
    if n == 100:
        put("gas_perclient_warm_100", gas_fmt(np.mean([r["settle_direct"] for r in rs[1:]]) / n), "Sec.5", pr)


# ---------------------------------------------------------------- main offline results (n = 10, exact ground truth)
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import configs
from boot import paired, holm

SUMF = os.path.join(RES, "summary", "test.json")
S = json.load(open(SUMF))
DS = ["mnist", "fmnist", "cifar10", "adult"]; SC = ["noniid", "mixed"]
BASES = ["mc", "anti", "tmc", "gtg", "kernel", "loo"]; SHOW = BASES + ["oa", "cv"]
BUD = [20, 40, 80, 160, 320]; BI = {b: i for i, b in enumerate(BUD)}
PS = "results/summary/test.json (code/analyze.py over results/offline/*.npz)"


def parse(k):
    m = re.match(r"(\w+?)_(mlp|cnn|lr)_(noniid|mixed)_s(\d+)_[0-9a-f]+_(acc|loss)$", k)
    return dict(ds=m.group(1), model=m.group(2), sc=m.group(3), seed=int(m.group(4)), util=m.group(5))


META = {k: parse(k) for k in S}
TESTSEEDS = set(configs.TEST_SEEDS)
def keys(util, ds=None, sc=None):
    return sorted(k for k, m in META.items() if m["util"] == util and m["model"] != "lr" and m["seed"] in TESTSEEDS
                  and (ds is None or m["ds"] == ds) and (sc is None or m["sc"] == sc))


def err(k, m, b):  # mean over repetitions of relerr_cum at budget b (fixed-cost methods have one entry)
    e = S[k][m]["relerr_cum"]; return float(np.mean(e[0] if len(e) == 1 else e[BI[b]]))


def metric(k, m, b, name):
    e = S[k][m][name]; return float(np.nanmean(e[0] if len(e) == 1 else e[BI[b]]))


f3 = lambda x: f"{x:.3f}"
f2 = lambda x: f"{x:.2f}"
for util in ("acc", "loss"):
    ks_all = keys(util)
    assert len(ks_all) == 40, (util, len(ks_all))  # 4 datasets x 2 scenarios x 5 seeds
    prov = f"{PS}; mean over 40 games (4 ds x 2 scen x 5 seeds), each the mean of 30 repetitions"
    for b in BUD:
        for m in SHOW + ["gtg01", "cv_anti", "cv_beta"]:
            put(f"agg_{util}_b{b}_{m}", f3(np.mean([err(k, m, b) for k in ks_all])), "agg", prov)
            put(f"agg_rho_{util}_b{b}_{m}", f2(np.mean([metric(k, m, b, "spearman") for k in ks_all])), "agg", prov)
        best = min(BASES, key=lambda m: np.mean([err(k, m, b) for k in ks_all]))
        bv = np.mean([err(k, best, b) for k in ks_all]); cv = np.mean([err(k, "cv", b) for k in ks_all])
        put(f"agg_{util}_b{b}_bestbase", f3(bv), "agg", prov + f"; best baseline = {best}")
        put(f"agg_{util}_b{b}_bestbase_name", {"mc": "MC", "anti": "Anti", "tmc": "TMC", "gtg": "GTG", "kernel": "Kernel", "loo": "LOO"}[best], "agg", prov)
        put(f"agg_{util}_b{b}_red", f"{100 * (bv - cv) / bv:.0f}", "agg", prov + "; percent reduction of CV vs best baseline")
        # bootstrap CV vs each baseline (pairs: game x repetition)
        res = [paired(S, ks_all, bl, bidx=BI[b]) for bl in BASES + ["oa"]]
        adj = holm(np.array([r[3] for r in res]))
        put(f"boot_{util}_b{b}_maxp", f"{max(adj):.4f}" if max(adj) >= 1e-4 else "10^{-4}", "agg", prov + "; Holm-adjusted paired bootstrap, 10000 resamples, max over baselines incl. OA")
        put(f"boot_{util}_b{b}_maxp_noOA", f"{max(adj[:-1]):.4f}" if max(adj[:-1]) >= 1e-4 else "10^{-4}", "agg", prov + "; Holm-adjusted, max over baselines excl. OA")
        put(f"boot_{util}_b{b}_oa_diff", f3(res[-1][0]), "agg", prov + "; mean (OA - CV) error difference")
        # in how many of the 8 settings is CV the best (mean over seeds)?
        wins = 0; lose = []
        for ds in DS:
            for sc in SC:
                kk = keys(util, ds, sc); assert len(kk) == 5
                mm = {m: np.mean([err(k, m, b) for k in kk]) for m in SHOW}
                if min(mm, key=mm.get) == "cv":
                    wins += 1
                else:
                    lose.append(f"{ds}-{sc}:{min(mm, key=mm.get)}")
        put(f"wins_{util}_b{b}", str(wins), "agg", prov + "; settings (of 8) where CV has the lowest mean error among MC,Anti,TMC,GTG,Kernel,LOO,OA,CV; others: " + ",".join(lose))
    # main table (B = 80) per dataset x scenario
    for ds in DS:
        for sc in SC:
            kk = keys(util, ds, sc)
            mm = {m: [err(k, m, 80) for k in kk] for m in SHOW}
            best = min(mm, key=lambda m: np.mean(mm[m]))
            for m in SHOW:
                v = f3(np.mean(mm[m]))
                put(f"tab_{util}_{ds}_{sc}_{m}", ("\\textbf{%s}" % v) if m == best else v, "Tab.main", f"{PS}; mean over 5 seeds of 30-rep means, B=80")
                sd = f3(np.std(mm[m])); sd = sd[1:] if sd.startswith("0.") else sd  # compact table format: .051
                put(f"tabsd_{util}_{ds}_{sc}_{m}", sd, "Tab.main", f"{PS}; std over 5 seeds (population std), B=80")
    # efficiency gaps (max over all games, budgets, repetitions, rounds)
    for m in ["mc", "anti", "tmc", "gtg", "kernel", "cv", "cv_beta", "oa"]:
        gmax = max(np.max(S[k][m]["effgap_max"]) for k in ks_all)
        e = int(np.floor(np.log10(gmax))) if gmax > 0 else 0
        put(f"effgap_{util}_{m}", f"{gmax / 10**e:.1f}\\times10^{{{e}}}", "Sec.exp", f"{PS}; max over 40 games x budgets x reps x rounds of |sum_i phi_i - gain|")
    # figure series: error vs budget per dataset (mean over 2 scenarios x 5 seeds)
    for ds in DS:
        kk = keys(util, ds)
        for m in ["mc", "anti", "tmc", "gtg", "kernel", "cv"]:
            put(f"fig_{util}_{ds}_{m}", ",".join(f"{np.mean([err(k, m, b) for k in kk]):.5f}" for b in BUD), "Fig.budget", f"{PS}; mean over 10 games")
            put(f"fig_cnt_{util}_{ds}_{m}", ",".join(f"{np.mean([metric(k, m, b, 'count') for k in kk]):.2f}" for b in BUD), "Fig.budget", f"{PS}; mean evaluations used")
        put(f"fig_{util}_{ds}_oa", f"{np.mean([err(k, 'oa', 80) for k in kk]):.5f}", "Fig.budget", f"{PS}; OA fixed cost")
        put(f"fig_cnt_{util}_{ds}_oa", f"{np.mean([metric(k, 'oa', 80, 'count') for k in kk]):.2f}", "Fig.budget", PS)
    # detection AUROC (mixed scenario only): exact SV vs estimators
    km = keys(util, sc="mixed")
    put(f"auroc_exact_{util}", f2(np.mean([S[k]["auroc_exact"] for k in km])), "Sec.exp", f"{PS}; mean over 20 mixed games; bad = noisy+free-rider")
    for m in ["mc", "gtg", "kernel", "oa", "cv"]:
        put(f"auroc_{util}_b80_{m}", f2(np.mean([metric(k, m, 80, "auroc") for k in km])), "Sec.exp", f"{PS}; B=80")
    # value of the free-rider (exact) and of noisy clients
    fr = [S[k]["exact_cum"][S[k]["kind"].index("freerider")] for k in km]
    put(f"freerider_pos_{util}", f"{sum(x > 0 for x in fr)}", "Sec.exp", f"{PS}; number of 20 mixed games where the free-rider's exact cumulative value is positive")

# evaluations CV needs to match the best baseline's error at B = 320 (log-log interpolation of the 40-game mean curves)
for util in ("acc", "loss"):
    ks_all = keys(util)
    best320 = min(BASES, key=lambda m: np.mean([err(k, m, 320) for k in ks_all]))
    target = np.mean([err(k, best320, 320) for k in ks_all])
    xs = np.array([np.mean([metric(k, "cv", b, "count") for k in ks_all]) for b in BUD])
    ys = np.array([np.mean([err(k, "cv", b) for k in ks_all]) for b in BUD])
    if ys[0] <= target:
        val = f"fewer than {xs[0]:.0f}"; note = "CV at its smallest budget already below target"
    else:
        j = int(np.argmax(ys <= target)) if np.any(ys <= target) else None
        if j is None:
            val = "more than 320"; note = "never reached"
        else:
            lx = np.interp(np.log(target), np.log(ys[j - 1:j + 1][::-1]), np.log(xs[j - 1:j + 1][::-1])); val = f"{np.exp(lx):.0f}"; note = "interpolated"
    put(f"match320_{util}_evals", val, "Sec.exp", f"{PS}; CV evaluations to reach the error of the best baseline ({best320}) at B=320 = {target:.4f}; {note}")
    put(f"match320_{util}_target", f3(target), "Sec.exp", PS)
    if note == "interpolated":
        put(f"match320_{util}_saving", f"{320 / float(val):.1f}", "Sec.exp", PS + "; 320 / interpolated CV evaluations")

# OA wins at the smallest budget; significance of CV vs every comparator at B >= 40 (both utilities)
for util in ("acc", "loss"):
    oaw = 0
    for ds in DS:
        for sc in SC:
            kk = keys(util, ds, sc); mm = {m: np.mean([err(k, m, 20) for k in kk]) for m in SHOW}
            oaw += min(mm, key=mm.get) == "oa"
    put(f"oawins_{util}_b20", str(oaw), "Sec.exp", PS + "; settings (of 8) where OA has the lowest mean error at B=20")
mx = 0.0
for util in ("acc", "loss"):
    for b in [x for x in BUD if x >= 40]:
        res = [paired(S, keys(util), bl, bidx=BI[b]) for bl in BASES + ["oa"]]
        assert all(r[0] > 0 for r in res), (util, b, [r[0] for r in res])  # CV better than every comparator
        mx = max(mx, float(np.max(holm(np.array([r[3] for r in res])))))
put("boot_all_b40up_maxp", f"{mx:.4f}", "Sec.exp", PS + "; max Holm-adjusted p over utilities, B in {40,...,320} and all 7 comparators; all differences favour CV")

# setup constants (from the frozen configs)
put("train_size", f"{configs.DATA['fmnist']['train_size']:,}".replace(",", "{,}"), "Sec.setup", "code/configs.py")
put("rounds", str(configs.BASE["rounds"]), "Sec.setup", "code/configs.py")
put("val_size_mlp", f"{configs.BASE['val_size']:,}".replace(",", "{,}"), "Sec.setup", "code/configs.py")
put("val_size_cnn", str(configs.DATA["mnist"]["val_size"]), "Sec.setup", "code/configs.py")
put("noise_pct", str(int(100 * configs.BASE["noise_frac"])), "Sec.setup", "code/configs.py")
put("reps", str(len(S[keys("acc")[0]]["cv"]["relerr_cum"][0])), "Sec.setup", PS)
put("budget_main", "80", "Sec.setup", "preregistered main budget")

# final global test accuracy per dataset (context)
for ds in DS:
    accs = []
    for gp in glob.glob(os.path.join(RES, "games", f"{ds}_*_s[0-4]_*.npz")):
        cfgg = json.loads(str(np.load(gp)["cfg"]))
        if cfgg["model"] != "lr" and cfgg["seed"] in TESTSEEDS:
            accs.append(float(np.load(gp)["test_acc"][-1]))
    put(f"final_acc_{ds}", f"{100 * np.mean(accs):.1f}", "Sec.exp", f"results/games/{ds}_*: final-round global test accuracy, mean over {len(accs)} games")
    tev = [float(np.mean(np.load(gp)["t_eval"])) for gp in glob.glob(os.path.join(RES, "games", f"{ds}_*_s[0-4]_*.npz"))]
    put(f"teval_ms_{ds}", f"{1000 * np.mean(tev):.1f}", "Sec.exp", f"results/games/{ds}_*: mean wall time per coalition evaluation (1 thread, shared machine)")

# residual analysis (exact tables)
R = json.load(open(os.path.join(RES, "summary", "resid.json")))
PR = "results/summary/resid.json (code/resid_analysis.py); per-round range of residual marginals / range of true marginals"
for util in ("acc", "loss"):
    allr = []
    for ds in DS:
        rr = [r["range_r"] / r["range_v"] for k, v in R.items() if v["utility"] == util and v["dataset"] == ds and v["model"] != "lr"
              and v["seed"] in TESTSEEDS for r in v["rows"] if r["range_v"] > 0]
        allr += rr
        q = np.percentile(rr, [25, 50, 75])
        put(f"fig_ratio_{util}_{ds}", ",".join(f"{x:.4f}" for x in q), "Fig.resid", PR + f"; quartiles over {len(rr)} rounds")
    put(f"ratio_med_{util}", f2(np.median(allr)), "Sec.exp", PR + f"; median over {len(allr)} rounds")
    put(f"ratio_lt1_{util}", f"{100 * np.mean(np.array(allr) < 1):.0f}", "Sec.exp", PR + "; percent of rounds with ratio < 1")
lr = [v for k, v in R.items() if v["model"] == "lr"]
if lr:
    mx = max(r["maxabs_r"] for v in lr for r in v["rows"])
    e = int(np.floor(np.log10(mx))) if mx > 0 else 0
    put("sanity_lr_maxresid", (f"{mx / 10**e:.1f}\\times10^{{{e}}}" if mx > 0 else "0"), "Sec.exp", "results/summary/resid.json; Adult softmax regression, max |v-s| over all coalitions, rounds, utilities")


# ---------------------------------------------------------------- scalability (n = 50, 100; live evaluations; FL seeds 0-2)
MNAME = {"mc": "MC", "anti": "Anti", "tmc": "TMC", "gtg": "GTG", "kernel": "Kernel", "cv": "CV-Shapley", "oa": "OA"}
SCAL_SEEDS = (0, 1, 2)


def scal_load(fpath):
    D = json.load(open(fpath)); outd = {"D": D}
    for util in ("acc", "loss"):
        refs = [r["ref_record"] for r in D["rows"] if "ref_record" in r and r["ref_record"]["utility"] == util]
        Phi = np.sum([r["ref"] for r in refs], 0); Vref = np.sum([r["ref_var"] for r in refs], 0)
        rows = [r for r in D["rows"] if r.get("utility") == util and "method" in r]
        outd[util] = (refs, Phi, Vref, rows)
    return outd


def scal_cerr(sd, util, m, B, reps):
    refs, Phi, Vref, rows = sd[util]
    def cum(rep):
        ests = [np.array(r["est"]) for r in rows if r["method"] == m and r["B"] == B and r["rep"] == rep]
        assert len(ests) == len(refs), (m, B, rep, len(ests)); return np.sum(ests, 0)
    se = [max(np.sum((cum(r) - Phi) ** 2) - Vref.sum(), 0.0) for r in reps]
    return float(np.sqrt(np.mean(se)) / np.linalg.norm(Phi))


CV5 = {}  # (n, utility) -> CV at B=5n has lower mean error than every sampling baseline at B=20n
for n in (50, 100):
    files = {}
    for sd_ in SCAL_SEEDS:
        fl = sorted(glob.glob(os.path.join(RES, "scal", f"scal_n{n}_s{sd_}_*.json")))
        if fl:
            files[sd_] = fl[0]
    if not files:
        continue
    if len(files) < len(SCAL_SEEDS):
        print(f"WARNING: n={n} has only seeds {sorted(files)}")
    SD = {k: scal_load(v) for k, v in files.items()}
    D0 = SD[min(SD)]["D"]; BUDS = D0["budgets"]
    PSC = (f"results/scal/scal_n{n}_s*.json (code/run_scal.py); FMNIST MLP mixed, FL seeds {sorted(files)}, "
           f"{len(D0['rounds'])} valued rounds each, 5 reps; mean over seeds of the reference-noise-corrected relative error")
    put(f"scal_nseeds_{n}", str(len(files)), "Sec.exp", PSC)
    for util in ("acc", "loss"):
        tag = "" if util == "acc" else "_loss"
        put(f"scal_refnoise_{n}{tag}", f"{np.mean([np.sqrt(sd[util][2].sum()) / np.linalg.norm(sd[util][1]) for sd in SD.values()]):.3f}",
            "Sec.exp", PSC + "; relative std of the reference, mean over seeds")
        if util == "acc":
            put(f"scal_refevals_{n}", gas_fmt(np.mean([r["ref_evals"] for sd in SD.values() for r in sd['acc'][0]])), "Sec.exp", PSC + "; mean evaluations per valued round")
        E = {}
        for m in ["mc", "anti", "tmc", "gtg", "kernel", "cv"]:
            for B in BUDS:
                E[(m, B)] = [scal_cerr(sd, util, m, B, range(5)) for sd in SD.values()]
                put(f"scal_{n}_b{B}_{m}{tag}", f"{np.mean(E[(m, B)]):.3f}", "Sec.exp", PSC)
            if util == "acc":
                put(f"fig_scal_{n}_{m}", ",".join(f"{np.mean(E[(m, B)]):.5f}" for B in BUDS), "Fig.scal", PSC)
                cnts = [np.mean([r["count"] for sd in SD.values() for r in sd["acc"][3] if r["method"] == m and r["B"] == B]) for B in BUDS]
                put(f"fig_scal_{n}_{m}_cnt", ",".join(f"{v:.1f}" for v in cnts), "Fig.scal", PSC)
                walls = [r["wall"] for sd in SD.values() for r in sd["acc"][3] if r["method"] == m and r["B"] == 10 * n and r["rep"] == 0]
                put(f"scal_wall_{n}_{m}", f"{np.mean(walls):.1f}", "Sec.exp", PSC + "; wall seconds per round at B=10n, rep 0 (no shared cache), 1 thread on a shared machine")
        if util == "acc":
            put(f"scal_{n}_kernel_b2n_int", gas_fmt(np.mean(E[("kernel", 2 * n)])), "Fig.scal caption", PSC + "; KernelSHAP at B=2n, rounded to an integer (off the plotted axis)")
        oa = [scal_cerr(sd, util, "oa", 0, [0]) for sd in SD.values()]
        put(f"scal_{n}_oa{tag}", f"{np.mean(oa):.3f}", "Sec.exp", PSC)
        if util == "acc":
            put(f"fig_scal_{n}_oa", f"{np.mean(oa):.5f}", "Fig.scal", PSC)
            put(f"fig_scal_{n}_oa_cnt", f"{np.mean([r['count'] for sd in SD.values() for r in sd['acc'][3] if r['method'] == 'oa']):.1f}", "Fig.scal", PSC)
            put(f"fig_scal_{n}_budgets", ",".join(str(b) for b in BUDS), "Fig.scal", PSC)
            put(f"scal_tsur_{n}", f"{np.mean([r['t_surrogate'] for sd in SD.values() for r in sd['acc'][0]]):.1f}", "Sec.exp", PSC + f"; seconds for {D0['TS']} surrogate permutations per round, 1 thread")
            put(f"scal_ts_{n}", f"{D0['TS']:,}".replace(",", "{,}"), "Sec.exp", PSC)
        for B in BUDS:
            errs = {m: np.mean(E[(m, B)]) for m in ["mc", "anti", "tmc", "gtg", "kernel", "cv"]}
            best = min(errs, key=errs.get); bb = min((m for m in errs if m != "cv"), key=errs.get)
            put(f"scal_{n}_b{B}_best{tag}", MNAME[best], "Sec.exp", PSC + "; best among sampling estimators (OA excluded)")
            put(f"scal_{n}_b{B}_bestbase{tag}", f"{errs[bb]:.3f}", "Sec.exp", PSC + f"; best baseline = {bb}")
            put(f"scal_{n}_b{B}_bestbase_name{tag}", MNAME[bb], "Sec.exp", PSC)
            put(f"scal_{n}_b{B}_red{tag}", f"{100 * (errs[bb] - errs['cv']) / errs[bb]:.0f}", "Sec.exp", PSC + "; percent reduction of CV vs best baseline")
            put(f"scal_{n}_b{B}_cvwins_oa{tag}", str(sum(c < o for c, o in zip(E[('cv', B)], oa))), "Sec.exp", PSC + "; seeds where CV < OA")
        # smallest budget multiple at which CV beats OA on the seed mean
        lt = [B for B in BUDS if np.mean(E[("cv", B)]) < np.mean(oa)]
        put(f"scal_{n}_cv_beats_oa_from{tag}", (f"{lt[0] // n}n" if lt else "none"), "Sec.exp", PSC + "; smallest B (as multiple of n) with mean CV error < mean OA error")
        CV5[(n, util)] = bool(np.mean(E[("cv", 5 * n)]) < min(np.mean(E[(m, 20 * n)]) for m in ["mc", "anti", "tmc", "gtg", "kernel"]))
        for sd_, sd in SD.items():
            for m in ["mc", "anti", "tmc", "gtg", "kernel", "cv"]:
                put(f"scal_{n}_s{sd_}_b{10 * n}_{m}{tag}", f"{scal_cerr(sd, util, m, 10 * n, range(5)):.3f}", "Supp.scal", PSC + f"; seed {sd_} only")
            put(f"scal_{n}_s{sd_}_oa{tag}", f"{scal_cerr(sd, util, 'oa', 0, [0]):.3f}", "Supp.scal", PSC + f"; seed {sd_} only")


cells = [(k, v) for k, v in NUMS.items() if re.match(r"scal_(50|100)_b\d+_best(_loss)?$", k)]
put("scal_cvbest_count", str(sum(v == "CV-Shapley" for k, v in cells)), "Sec.exp", "derived from scal_*_best keys; cells (n, utility, budget) where CV has the lowest error among sampling estimators")
put("scal_cells_total", str(len(cells)), "Sec.exp", "number of (n, utility, budget) cells")
put("scal_cv5n_beats_base20n", str(sum(CV5.values())), "Sec.exp", "derived from scal_* errors (mean over 3 seeds); (n, utility) pairs where CV at B=5n beats every sampling baseline at B=20n")
put("scal_pairs_total", str(len(CV5)), "Sec.exp", "number of (n, utility) pairs in the scalability study")


# ---------------------------------------------------------------- surrogate timing (n = 10)
TF = os.path.join(RES, "summary", "timing.json")
if os.path.exists(TF):
    tm = json.load(open(TF)); PT = "results/summary/timing.json (code/time_surrogate.py; median of 5 rounds, 1 thread, shared machine)"
    for ds, v in tm.items():
        put(f"tsur_ms_{ds}", f"{1000 * v['surrogate_exact_s']:.0f}", "Sec.exp", PT + "; surrogate table for 1024 coalitions + exact SV")
        put(f"tsur_equiv_{ds}", f"{v['surrogate_exact_s'] / v['t_eval_s']:.1f}", "Sec.exp", PT + "; surrogate time / one coalition evaluation")

# ---------------------------------------------------------------- budget balance per round (n = 10, accuracy, B = 80)
PO = "results/offline/*_acc.npz (40 test federations x 20 rounds; 30 repetitions for sampling estimators)"
viol = {m: [] for m in ["mc", "anti", "tmc", "gtg", "kernel", "cv", "oa"]}
for k in keys("acc"):
    d = np.load(os.path.join(RES, "offline", k + ".npz")); V64 = d["vtab"].astype(np.float64); gain = V64[:, -1] - V64[:, 0]
    for m in viol:
        est = d["est_" + m]; bi = 0 if est.shape[0] == 1 else BI[80]
        viol[m].append((np.abs(est[bi].sum(-1) - gain[None, :]) > 1e-6).ravel())
for m, v in viol.items():
    put(f"effviol_{m}", f"{100 * np.mean(np.concatenate(v)):.1f}", "Sec.exp", PO + "; percent of per-round estimates with |sum - gain| > 1e-6 (one fixed-point unit), B=80")

# ---------------------------------------------------------------- time-matched view (n = 10, accuracy)
for ds in DS:
    kk = keys("acc", ds)
    cv80 = np.mean([err(k, "cv", 80) for k in kk])
    b160 = {m: np.mean([err(k, m, 160) for k in kk]) for m in BASES}; bn = min(b160, key=b160.get)
    put(f"tm_{ds}_cv80", f3(cv80), "Sec.exp", f"{PS}; mean over 10 games")
    put(f"tm_{ds}_best160", f3(b160[bn]), "Sec.exp", f"{PS}; best baseline at B=160 = {bn}")
    put(f"tm_{ds}_best160_name", MNAME[bn], "Sec.exp", PS)
put("tm_cv_wins_all", str(sum(float(np.mean([err(k, "cv", 80) for k in keys("acc", ds)])) <
                              min(np.mean([err(k, m, 160) for k in keys("acc", ds)]) for m in BASES) for ds in DS)), "Sec.exp",
    PS + "; datasets (of 4) where CV at B=80 beats every baseline at B=160")

# ---------------------------------------------------------------- Prop. 2 sanity (softmax regression on Adult)
lrk = [k for k, m in META.items() if m["model"] == "lr" and m["util"] == "acc"]
if lrk:
    put("sanity_lr_cv_err", sci(max(np.max(S[k]['cv']['relerr_cum']) for k in lrk)),
        "Sec.exp", PS + "; max relative error of CV over budgets and repetitions on the softmax-regression federation")

# ---------------------------------------------------------------- full bootstrap table (supplement)
for util in ("acc", "loss"):
    ks_all = keys(util)
    for b in BUD:
        bl = BASES + ["oa"]; res = [paired(S, ks_all, x, bidx=BI[b]) for x in bl]
        adj = holm(np.array([r[3] for r in res]))
        for x, r, pa in zip(bl, res, adj):
            pre = f"bt_{util}_b{b}_{x}"
            put(pre + "_d", f3(r[0]), "Supp.boot", PS + "; mean (baseline - CV) over 1200 game x repetition pairs (OA/LOO: 1 rep per game, broadcast)")
            put(pre + "_ci", f"[{r[1]:.3f}, {r[2]:.3f}]", "Supp.boot", PS + "; 95% paired bootstrap CI, 10000 resamples")
            put(pre + "_p", f"{pa:.4f}", "Supp.boot", PS + "; Holm-adjusted over 7 comparisons")

# ---------------------------------------------------------------- local-epoch sensitivity (supplementary analysis, not preregistered)
SF = os.path.join(RES, "summary", "sens.json")
if os.path.exists(SF):
    SS = json.load(open(SF)); PSS = "results/summary/sens.json (code/run_sens.py, code/analyze_sens.py) and E=1 from " + PS
    def sens_keys(util, ds, E):
        if E == 1:
            return [("T", k) for k in keys(util, ds)]
        return [("S", k) for k, v in SS.items() if v["utility"] == util and v["cfg"]["dataset"] == ds and v["cfg"]["local_epochs"] == E]
    def serr(src, k, m, b):
        e = (S if src == "T" else SS)[k][m]["relerr_cum"]; return float(np.mean(e[0] if len(e) == 1 else e[BI[b]]))
    Es = [1] + list(configs.SENS_EPOCHS)
    for util in ("acc", "loss"):
        for ds in ("fmnist", "adult"):
            series = {"cv": [], "oa": [], "best": [], "ratio": []}
            for E in Es:
                kk = sens_keys(util, ds, E); assert len(kk) == 10, (util, ds, E, len(kk))
                bb = {m: np.mean([serr(src, k, m, 80) for src, k in kk]) for m in BASES}; bn = min(bb, key=bb.get)
                cv = np.mean([serr(src, k, "cv", 80) for src, k in kk]); oa = np.mean([serr(src, k, "oa", 80) for src, k in kk])
                if E == 1:
                    rr = [r["range_r"] / r["range_v"] for kname, v in R.items() if v["utility"] == util and v["dataset"] == ds and v["model"] != "lr"
                          and v["seed"] in TESTSEEDS for r in v["rows"] if r["range_v"] > 0]
                else:
                    rr = [x for src, k in kk for x in SS[k]["range_ratio"]]
                pre = f"sens_{util}_{ds}_e{E}"
                put(pre + "_cv", f3(cv), "Sec.exp", PSS + "; B=80, mean over 10 games")
                put(pre + "_oa", f3(oa), "Sec.exp", PSS)
                put(pre + "_best", f3(bb[bn]), "Sec.exp", PSS + f"; best baseline = {bn}")
                put(pre + "_bestname", MNAME[bn], "Sec.exp", PSS)
                put(pre + "_red", f"{100 * (bb[bn] - cv) / bb[bn]:.0f}", "Sec.exp", PSS + "; percent reduction vs best baseline")
                put(pre + "_ratio", f2(np.median(rr)), "Sec.exp", PSS + f"; median residual/true marginal range ratio over {len(rr)} rounds")
                series["cv"].append(cv); series["oa"].append(oa); series["best"].append(bb[bn]); series["ratio"].append(float(np.median(rr)))
                if util == "acc":
                    if E == 1:
                        nm = [float(np.mean(np.load(gp)["norms"])) for gp in glob.glob(os.path.join(RES, "games", f"{ds}_mlp_*_s[0-4]_*.npz"))]
                    else:
                        nm = [SS[k]["norm_mean"] for src, k in kk]
                    put(f"sens_norm_{ds}_e{E}", f2(np.mean(nm)), "Sec.exp", PSS + "; mean client update norm (L2) over rounds and games")
    reds, mono = [], 0
    for util in ("acc", "loss"):
        for ds in ("fmnist", "adult"):
            r = [float(NUMS[f"sens_{util}_{ds}_e{E}_red"]) for E in Es]; reds += r
            rat = [float(NUMS[f"sens_{util}_{ds}_e{E}_ratio"]) for E in Es]; cvs = [float(NUMS[f"sens_{util}_{ds}_e{E}_cv"]) for E in Es]
            mono += all(np.diff(rat) >= 0) and all(np.diff(cvs) >= 0)
    put("sens_min_red", f"{min(reds):.0f}", "Sec.exp", PSS + "; minimum percent reduction of CV vs best baseline over 2 utilities x 2 datasets x 3 epoch settings")
    put("sens_monotone", str(mono), "Sec.exp", PSS + "; series (of 4: utility x dataset) where both the range ratio and the CV error are non-decreasing in E")


open(OUT, "w").write("%% Auto-generated by code/write_numbers.py on %s. Do not edit by hand.\n" % datetime.date.today()
                     + "\n".join(lines) + "\n")
print("wrote", len(lines), "keys to", OUT)
