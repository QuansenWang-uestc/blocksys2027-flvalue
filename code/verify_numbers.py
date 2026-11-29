"""Independent recomputation of every number cited in the manuscript and the supplement.
Does NOT import write_numbers.py, analyze.py, boot.py or resid_analysis.py: every metric is re-implemented here from the raw
result files (results/offline, results/games, results/scal, results/sens, results/chain, results/summary/timing.json).
Exact Shapley values are recomputed from the stored utility tables. Prints one line per checked key and exits 1 on any failure.
Run: /home/zyc/auto/research/_shared/venv/bin/python code/verify_numbers.py"""
import os, re, sys, glob, json, math, itertools
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(ROOT, "results")
MAN = os.path.join(ROOT, "manuscript"); SUP = os.path.join(ROOT, "supplementary")

# ---------------------------------------------------------------- numbers.tex and the keys actually cited
NUM = {}
for line in open(os.path.join(MAN, "numbers.tex"), encoding="utf8"):
    m = re.match(r"\\defres\{([^}]*)\}\{(.*)\}  %", line)
    if m:
        NUM[m.group(1)] = m.group(2)
cited = set()
for f in glob.glob(os.path.join(MAN, "*.tex")) + glob.glob(os.path.join(SUP, "*.tex")) + glob.glob(os.path.join(ROOT, "figures_src", "*.tex")):
    if os.path.basename(f) == "numbers.tex":
        continue
    body = re.sub(r"(?<!\\)%.*", "", open(f, encoding="utf8").read())  # LaTeX comments are not citations
    cited |= set(re.findall(r"\\res\{([A-Za-z0-9_]+)\}", body))
FIGKEYS = {k for k in NUM if k.startswith("fig")}  # plotted series (read by make_figures.py)
CHECK = cited | FIGKEYS
REF = {}  # key -> recomputed value (float, str, or list)


def parse(v):
    v = v.replace("\\textbf{", "").replace("}", "").replace("{,", "").replace("{", "")
    m = re.match(r"^([-\d.]+)\\times10\^(-?\d+)$", v)
    if m:
        return float(m.group(1)) * 10 ** int(m.group(2))
    try:
        return float(v)
    except ValueError:
        return v


def decimals(v):
    v = v.replace("\\textbf{", "").replace("}", "").replace("{,", "")
    m = re.match(r"^-?\d*\.(\d+)", v)
    return len(m.group(1)) if m else 0


# ---------------------------------------------------------------- own primitives
def shapley_exact(table, n):
    """Exact SV via the subset formula, implemented independently (loop over sizes)."""
    full = 1 << n; masks = np.arange(full); size = np.array([bin(x).count("1") for x in masks])
    phi = np.zeros(n)
    for i in range(n):
        without = masks[(masks & (1 << i)) == 0]
        k = size[without]
        w = np.array([math.factorial(int(a)) * math.factorial(n - int(a) - 1) for a in k], dtype=float) / math.factorial(n)
        phi[i] = float(np.dot(w, table[without | (1 << i)] - table[without]))
    return phi


def ranks(x):
    x = np.asarray(x, float); o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[o[j + 1]] == x[o[i]]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2.0; i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b); ra -= ra.mean(); rb -= rb.mean()
    return float(ra @ rb / math.sqrt((ra @ ra) * (rb @ rb)))


def auc(score, lab):
    pos, neg = score[lab == 1], score[lab == 0]
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))


def marg_range(tab, n):
    masks = np.arange(1 << n); ds = []
    for i in range(n):
        S = masks[(masks & (1 << i)) == 0]; ds.append(tab[S | (1 << i)] - tab[S])
    d = np.concatenate(ds); return float(d.max() - d.min())


# ---------------------------------------------------------------- n = 10 offline results
BUD = [20, 40, 80, 160, 320]; BI = {b: i for i, b in enumerate(BUD)}
BASES = ["mc", "anti", "tmc", "gtg", "kernel", "loo"]; SHOW = BASES + ["oa", "cv"]
NAMEMAP = {"mc": "MC", "anti": "Anti", "tmc": "TMC", "gtg": "GTG", "kernel": "Kernel", "loo": "LOO", "cv": "CV-Shapley", "oa": "OA"}
ALLM = SHOW + ["gtg01", "cv_anti", "cv_beta"]
G = {}  # (util, ds, sc, seed) -> dict
for f in sorted(glob.glob(os.path.join(RES, "offline", "*.npz"))):
    b = os.path.basename(f)
    m = re.match(r"(\w+?)_(mlp|cnn|lr)_(noniid|mixed)_s(\d+)_[0-9a-f]+_(acc|loss)\.npz$", b)
    ds, model, sc, seed, util = m.group(1), m.group(2), m.group(3), int(m.group(4)), m.group(5)
    if seed >= 100:
        continue
    d = np.load(f); V = d["vtab"].astype(np.float64); T = V.shape[0]; n = 10
    ex = np.array([shapley_exact(V[t], n) for t in range(T)])
    assert np.allclose(ex, d["exact"], atol=1e-9), b
    cum = ex.sum(0); gain = V[:, -1] - V[:, 0]
    rec = {"model": model, "cum": cum, "gain": gain, "kind": d["kind"], "V": V, "S": d["stab"].astype(np.float64)}
    for nm in ALLM:
        est = d["est_" + nm]; ce = est.sum(2)
        rec["err_" + nm] = np.linalg.norm(ce - cum, axis=-1) / np.linalg.norm(cum)  # (B, R)
        rec["est_" + nm] = est; rec["cnt_" + nm] = d["cnt_" + nm]
    G[(util, ds, sc, seed, model)] = rec
DS = ["mnist", "fmnist", "cifar10", "adult"]; SC = ["noniid", "mixed"]


def games(util, ds=None, sc=None):
    return [v for k, v in sorted(G.items()) if k[0] == util and k[4] != "lr" and (ds is None or k[1] == ds) and (sc is None or k[2] == sc)]


def e(rec, m, b):
    a = rec["err_" + m]; return float(a[0 if a.shape[0] == 1 else BI[b]].mean())


for util in ("acc", "loss"):
    gs = games(util); assert len(gs) == 40, len(gs)
    for b in BUD:
        means = {m: float(np.mean([e(r, m, b) for r in gs])) for m in ALLM}
        for m in ALLM:
            REF[f"agg_{util}_b{b}_{m}"] = means[m]
            a = [np.mean([spearman(r["est_" + m][0 if r["est_" + m].shape[0] == 1 else BI[b], rep].sum(0), r["cum"])
                          for rep in range(r["est_" + m].shape[1])]) for r in gs]
            REF[f"agg_rho_{util}_b{b}_{m}"] = float(np.mean(a))
        best = min(BASES, key=lambda m: means[m])
        REF[f"agg_{util}_b{b}_bestbase"] = means[best]; REF[f"agg_{util}_b{b}_bestbase_name"] = NAMEMAP[best] if best != "cv" else best
        REF[f"agg_{util}_b{b}_red"] = 100 * (means[best] - means["cv"]) / means[best]
        wins = 0; oaw = 0
        for ds in DS:
            for sc in SC:
                mm = {m: np.mean([e(r, m, b) for r in games(util, ds, sc)]) for m in SHOW}
                wins += min(mm, key=mm.get) == "cv"; oaw += min(mm, key=mm.get) == "oa"
        REF[f"wins_{util}_b{b}"] = wins
        if b == 20:
            REF[f"oawins_{util}_b20"] = oaw
    for ds in DS:
        for sc in SC:
            gg = games(util, ds, sc); assert len(gg) == 5
            mm = {m: [e(r, m, 80) for r in gg] for m in SHOW}
            for m in SHOW:
                REF[f"tab_{util}_{ds}_{sc}_{m}"] = float(np.mean(mm[m])); REF[f"tabsd_{util}_{ds}_{sc}_{m}"] = float(np.std(mm[m]))
    for m in ["mc", "anti", "tmc", "gtg", "kernel", "cv", "cv_beta", "oa"]:
        gm = 0.0
        for r in gs:
            gm = max(gm, float(np.max(np.abs(r["est_" + m].sum(-1) - r["gain"]))))
        REF[f"effgap_{util}_{m}"] = gm
    for ds in DS:
        gg = games(util, ds)
        for m in ["mc", "anti", "tmc", "gtg", "kernel", "cv"]:
            REF[f"fig_{util}_{ds}_{m}"] = [float(np.mean([e(r, m, b) for r in gg])) for b in BUD]
            REF[f"fig_cnt_{util}_{ds}_{m}"] = [float(np.mean([r["cnt_" + m][BI[b]].mean() for r in gg])) for b in BUD]
        REF[f"fig_{util}_{ds}_oa"] = float(np.mean([e(r, "oa", 80) for r in gg]))
        REF[f"fig_cnt_{util}_{ds}_oa"] = float(np.mean([r["cnt_oa"].mean() for r in gg]))
    km = games(util, sc="mixed")
    lab = lambda r: np.array([k in ("noisy", "freerider") for k in r["kind"]]).astype(int)
    REF[f"auroc_exact_{util}"] = float(np.mean([auc(-r["cum"], lab(r)) for r in km]))
    for m in ["mc", "gtg", "kernel", "oa", "cv"]:
        REF[f"auroc_{util}_b80_{m}"] = float(np.mean([np.mean([auc(-r["est_" + m][0 if m == "oa" else BI[80], rep].sum(0), lab(r))
                                                               for rep in range(r["est_" + m].shape[1])]) for r in km]))
    REF[f"freerider_pos_{util}"] = sum(r["cum"][list(r["kind"]).index("freerider")] > 0 for r in km)
    # evaluations to match the best baseline at B=320 (log-log interpolation of mean curves)
    best320 = min(BASES, key=lambda m: np.mean([e(r, m, 320) for r in gs])); target = np.mean([e(r, best320, 320) for r in gs])
    xs = np.array([np.mean([r["cnt_cv"][BI[b]].mean() for r in gs]) for b in BUD]); ys = np.array([np.mean([e(r, "cv", b) for r in gs]) for b in BUD])
    j = int(np.argmax(ys <= target)); assert j > 0 and ys[j] <= target
    t = (math.log(target) - math.log(ys[j - 1])) / (math.log(ys[j]) - math.log(ys[j - 1]))
    ev = math.exp(math.log(xs[j - 1]) + t * (math.log(xs[j]) - math.log(xs[j - 1])))
    REF[f"match320_{util}_evals"] = ev; REF[f"match320_{util}_target"] = target; REF[f"match320_{util}_saving"] = 320 / round(ev)


# ---------------------------------------------------------------- bootstrap (own implementation, different seed)
def boot(util, base, b, nb=10000, seed=2024):
    diffs = []
    for r in games(util):
        bb = r["err_" + base]; bb = bb[0] if bb.shape[0] == 1 else bb[BI[b]]
        diffs.append(bb - r["err_cv"][BI[b]])  # broadcast for fixed-cost methods
    d = np.concatenate(diffs); rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(nb, len(d))); bs = d[idx].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5]); p = max(2 * min(np.mean(bs <= 0), np.mean(bs >= 0)), 1 / nb)
    return float(d.mean()), float(lo), float(hi), p


def holm(ps):
    o = np.argsort(ps); m = len(ps); out = np.zeros(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * ps[i])); out[i] = run
    return out


BOOT_P = {}
mx40 = 0.0
for util in ("acc", "loss"):
    for b in BUD:
        bl = BASES + ["oa"]; rr = [boot(util, x, b) for x in bl]; adj = holm(np.array([r[3] for r in rr]))
        for x, r, pa in zip(bl, rr, adj):
            REF[f"bt_{util}_b{b}_{x}_d"] = r[0]; REF[f"bt_{util}_b{b}_{x}_ci"] = (r[1], r[2]); BOOT_P[f"bt_{util}_b{b}_{x}_p"] = pa
        BOOT_P[f"boot_{util}_b{b}_maxp"] = float(adj.max()); REF[f"boot_{util}_b{b}_oa_diff"] = rr[-1][0]
        if b >= 40:
            assert all(r[0] > 0 for r in rr); mx40 = max(mx40, float(adj.max()))
BOOT_P["boot_all_b40up_maxp"] = mx40

# ---------------------------------------------------------------- budget-balance violations, time-matched view, sanity
for m in ["mc", "anti", "tmc", "gtg", "kernel", "cv", "oa"]:
    v = []
    for r in games("acc"):
        est = r["est_" + m]; est = est[0] if est.shape[0] == 1 else est[BI[80]]
        v.append((np.abs(est.sum(-1) - r["gain"][None, :]) > 1e-6).ravel())
    REF[f"effviol_{m}"] = 100 * float(np.mean(np.concatenate(v)))
tmw = 0
for ds in DS:
    gg = games("acc", ds); cv80 = np.mean([e(r, "cv", 80) for r in gg]); b160 = {m: np.mean([e(r, m, 160) for r in gg]) for m in BASES}
    bn = min(b160, key=b160.get); REF[f"tm_{ds}_cv80"] = cv80; REF[f"tm_{ds}_best160"] = b160[bn]; REF[f"tm_{ds}_best160_name"] = NAMEMAP[bn]
    tmw += cv80 < b160[bn]
REF["tm_cv_wins_all"] = tmw
lr = [v for k, v in G.items() if k[4] == "lr"]
REF["sanity_lr_maxresid"] = max(float(np.max(np.abs(r["V"] - r["S"]))) for r in lr)
REF["sanity_lr_cv_err"] = max(float(np.max(r["err_cv"])) for k, r in G.items() if k[4] == "lr" and k[0] == "acc")

# residual/true marginal range ratios
for util in ("acc", "loss"):
    allr = []
    for ds in DS:
        rr = []
        for r in games(util, ds):
            for t in range(r["V"].shape[0]):
                rv = marg_range(r["V"][t], 10)
                if rv > 0:
                    rr.append(marg_range(r["V"][t] - r["S"][t], 10) / rv)
        REF[f"fig_ratio_{util}_{ds}"] = list(np.percentile(rr, [25, 50, 75])); allr += rr
    REF[f"ratio_med_{util}"] = float(np.median(allr)); REF[f"ratio_lt1_{util}"] = 100 * float(np.mean(np.array(allr) < 1))

# ---------------------------------------------------------------- setup constants, accuracy, timing
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import configs
REF["train_size"] = configs.DATA["fmnist"]["train_size"]; REF["rounds"] = configs.BASE["rounds"]
REF["val_size_mlp"] = configs.BASE["val_size"]; REF["val_size_cnn"] = configs.DATA["mnist"]["val_size"]
REF["noise_pct"] = 100 * configs.BASE["noise_frac"]; REF["budget_main"] = 80
REF["reps"] = games("acc")[0]["err_cv"].shape[1]
for ds in DS:
    gp = [g for g in glob.glob(os.path.join(RES, "games", f"{ds}_*_s[0-4]_*.npz")) if "_lr_" not in g]
    assert len(gp) == 10, (ds, len(gp))
    REF[f"final_acc_{ds}"] = 100 * float(np.mean([np.load(g)["test_acc"][-1] for g in gp]))
tm = json.load(open(os.path.join(RES, "summary", "timing.json")))
for ds, v in tm.items():
    REF[f"tsur_ms_{ds}"] = 1000 * v["surrogate_exact_s"]
    tev = np.mean([float(np.mean(np.load(g)["t_eval"])) for g in [os.path.join(RES, "games", v["game"])]])
    REF[f"tsur_equiv_{ds}"] = v["surrogate_exact_s"] / tev

# ---------------------------------------------------------------- scalability (own reference-corrected error)
def scal_files(n):
    return [sorted(glob.glob(os.path.join(RES, "scal", f"scal_n{n}_s{s}_*.json")))[0] for s in (0, 1, 2)
            if glob.glob(os.path.join(RES, "scal", f"scal_n{n}_s{s}_*.json"))]


SMETH = ["mc", "anti", "tmc", "gtg", "kernel", "cv"]
CV5V = {}
for n in (50, 100):
    fl = scal_files(n)
    if not fl:
        continue
    REF[f"scal_nseeds_{n}"] = len(fl)
    data = [json.load(open(f)) for f in fl]; BUDS = data[0]["budgets"]
    for util in ("acc", "loss"):
        tag = "" if util == "acc" else "_loss"
        def errs(D, m, B, reps):
            refs = [r["ref_record"] for r in D["rows"] if "ref_record" in r and r["ref_record"]["utility"] == util]
            Phi = np.sum([x["ref"] for x in refs], 0); var = float(np.sum([x["ref_var"] for x in refs]))
            out = []
            for rep in reps:
                est = [r["est"] for r in D["rows"] if r.get("utility") == util and r.get("method") == m and r.get("B") == B and r.get("rep") == rep]
                assert len(est) == len(refs)
                out.append(max(float(np.sum((np.sum(est, 0) - Phi) ** 2)) - var, 0.0))
            return math.sqrt(np.mean(out)) / float(np.linalg.norm(Phi)), math.sqrt(var) / float(np.linalg.norm(Phi))
        REF[f"scal_refnoise_{n}{tag}"] = float(np.mean([errs(D, "cv", BUDS[0], [0])[1] for D in data]))
        E = {(m, B): [errs(D, m, B, range(5))[0] for D in data] for m in SMETH for B in BUDS}
        oa = [errs(D, "oa", 0, [0])[0] for D in data]
        if util == "acc":
            REF[f"scal_{n}_kernel_b2n_int"] = float(np.mean(E[("kernel", 2 * n)]))
        REF[f"scal_{n}_oa{tag}"] = float(np.mean(oa))
        for B in BUDS:
            for m in SMETH:
                REF[f"scal_{n}_b{B}_{m}{tag}"] = float(np.mean(E[(m, B)]))
            mm = {m: np.mean(E[(m, B)]) for m in SMETH}; bb = min((m for m in SMETH if m != "cv"), key=mm.get)
            REF[f"scal_{n}_b{B}_best{tag}"] = NAMEMAP[min(mm, key=mm.get)]
            REF[f"scal_{n}_b{B}_bestbase{tag}"] = mm[bb]; REF[f"scal_{n}_b{B}_bestbase_name{tag}"] = NAMEMAP[bb]
            REF[f"scal_{n}_b{B}_red{tag}"] = 100 * (mm[bb] - mm["cv"]) / mm[bb]
            REF[f"scal_{n}_b{B}_cvwins_oa{tag}"] = sum(c < o for c, o in zip(E[("cv", B)], oa))
        lt = [B for B in BUDS if np.mean(E[("cv", B)]) < np.mean(oa)]
        REF[f"scal_{n}_cv_beats_oa_from{tag}"] = f"{lt[0] // n}n" if lt else "none"
        CV5V[(n, util)] = float(np.mean(E[("cv", 5 * n)])) < min(float(np.mean(E[(m, 20 * n)])) for m in ("mc", "anti", "tmc", "gtg", "kernel"))
        if util == "acc":
            for m in SMETH:
                REF[f"fig_scal_{n}_{m}"] = [float(np.mean(E[(m, B)])) for B in BUDS]
                REF[f"fig_scal_{n}_{m}_cnt"] = [float(np.mean([r["count"] for D in data for r in D["rows"] if r.get("utility") == "acc"
                                                               and r.get("method") == m and r.get("B") == B])) for B in BUDS]
            REF[f"fig_scal_{n}_oa"] = float(np.mean(oa)); REF[f"fig_scal_{n}_budgets"] = [float(b) for b in BUDS]
            REF[f"fig_scal_{n}_oa_cnt"] = float(np.mean([r["count"] for D in data for r in D["rows"] if r.get("utility") == "acc" and r.get("method") == "oa"]))
            refs_all = [r["ref_record"] for D in data for r in D["rows"] if "ref_record" in r and r["ref_record"]["utility"] == "acc"]
            REF[f"scal_refevals_{n}"] = float(np.mean([x["ref_evals"] for x in refs_all]))
            REF[f"scal_tsur_{n}"] = float(np.mean([x["t_surrogate"] for x in refs_all]))
            REF[f"scal_ts_{n}"] = float(data[0]["TS"])
            for m in SMETH:
                REF[f"scal_wall_{n}_{m}"] = float(np.mean([r["wall"] for D in data for r in D["rows"] if r.get("utility") == "acc"
                                                           and r.get("method") == m and r.get("B") == 10 * n and r.get("rep") == 0]))
        for si, D in enumerate(data):
            sd = int(re.search(r"_s(\d+)_", fl[si]).group(1))
            for m in SMETH:
                REF[f"scal_{n}_s{sd}_b{10 * n}_{m}{tag}"] = errs(D, m, 10 * n, range(5))[0]
            REF[f"scal_{n}_s{sd}_oa{tag}"] = errs(D, "oa", 0, [0])[0]

cells = [v for k, v in REF.items() if re.match(r"scal_(50|100)_b\d+_best(_loss)?$", k)]
REF["scal_cvbest_count"] = sum(v == "CV-Shapley" for v in cells); REF["scal_cells_total"] = len(cells)
REF["scal_cv5n_beats_base20n"] = sum(CV5V.values()); REF["scal_pairs_total"] = len(CV5V)

# ---------------------------------------------------------------- local-epoch sensitivity
SS = {}
for f in glob.glob(os.path.join(RES, "sens", "offline", "*.npz")):
    d = np.load(f); cfg = json.loads(str(d["cfg"])); V = d["vtab"].astype(np.float64)
    ex = np.array([shapley_exact(V[t], 10) for t in range(V.shape[0])]); cum = ex.sum(0)
    rec = {"util": str(d["utility"]), "ds": cfg["dataset"], "E": cfg["local_epochs"], "V": V, "S": d["stab"].astype(np.float64), "cfg": cfg}
    for m in SHOW:
        rec["err_" + m] = np.linalg.norm(d["est_" + m].sum(2) - cum, axis=-1) / np.linalg.norm(cum)
    gname = os.path.basename(f)[: -len("_" + rec["util"] + ".npz")]
    rec["norm"] = float(np.mean(np.load(os.path.join(RES, "sens", "games", gname + ".npz"))["norms"]))
    SS[os.path.basename(f)] = rec
Es = [1] + list(configs.SENS_EPOCHS); reds = []; mono = 0
for util in ("acc", "loss"):
    for ds in ("fmnist", "adult"):
        rat_s, cv_s = [], []
        for E_ in Es:
            if E_ == 1:
                gg = games(util, ds); gg = [r for r in gg]
                nm = [float(np.mean(np.load(g)["norms"])) for g in glob.glob(os.path.join(RES, "games", f"{ds}_mlp_*_s[0-4]_*.npz"))]
            else:
                gg = [r for r in SS.values() if r["util"] == util and r["ds"] == ds and r["E"] == E_]; nm = [r["norm"] for r in gg]
            assert len(gg) == 10, (util, ds, E_, len(gg))
            bb = {m: np.mean([e(r, m, 80) for r in gg]) for m in BASES}; bn = min(bb, key=bb.get); cv = np.mean([e(r, "cv", 80) for r in gg])
            rr = [marg_range(r["V"][t] - r["S"][t], 10) / marg_range(r["V"][t], 10) for r in gg for t in range(r["V"].shape[0]) if marg_range(r["V"][t], 10) > 0]
            p = f"sens_{util}_{ds}_e{E_}"
            REF[p + "_cv"] = cv; REF[p + "_oa"] = np.mean([e(r, "oa", 80) for r in gg]); REF[p + "_best"] = bb[bn]
            REF[p + "_bestname"] = NAMEMAP[bn]; REF[p + "_red"] = 100 * (bb[bn] - cv) / bb[bn]; REF[p + "_ratio"] = float(np.median(rr))
            reds.append(round(100 * (bb[bn] - cv) / bb[bn])); rat_s.append(round(float(np.median(rr)), 2)); cv_s.append(round(cv, 3))
            if util == "acc":
                REF[f"sens_norm_{ds}_e{E_}"] = float(np.mean(nm))
        mono += all(np.diff(rat_s) >= 0) and all(np.diff(cv_s) >= 0)
REF["sens_min_red"] = min(reds); REF["sens_monotone"] = mono

# ---------------------------------------------------------------- gas (real local EVM runs)
g0 = json.load(open(os.path.join(RES, "chain", "gas.json"))); assert g0["unbalanced_reverts"] is True
REF["solc_version"] = g0["solc"]
GR = json.load(open(os.path.join(RES, "chain", "gas_real.json")))
REF["evm_fork"] = GR["runs"][0]["evm_fork"].replace("VM", ""); REF["gas_deploy"] = GR["runs"][0]["deploy_gas"]
for run in GR["runs"]:
    n = run["n"]; rs = run["rounds"]; assert run["credit_matches"]
    REF[f"gas_settle_cold_{n}"] = rs[0]["settle_direct"]; REF[f"gas_settle_warm_{n}"] = np.mean([r["settle_direct"] for r in rs[1:]])
    REF[f"gas_commit_{n}"] = np.mean([r["commit"] for r in rs]); REF[f"gas_root_{n}"] = np.mean([r["root"] for r in rs[1:]])
    REF[f"gas_claim_mean_{n}"] = np.mean([r["claim_mean"] for r in rs[1:]]); REF[f"gas_rounds_{n}"] = len(rs)
    REF[f"gas_neg_pct_{n}"] = 100 * np.mean([r["n_negative"] for r in rs]) / n
    REF[f"gas_perclient_warm_{n}"] = np.mean([r["settle_direct"] for r in rs[1:]]) / n
    if n == 10:
        REF["gas_total_10"] = sum(r["commit"] + r["settle_direct"] for r in rs)

# ---------------------------------------------------------------- compare
fails, ok, skipped = [], 0, []
for k in sorted(CHECK):
    if k not in NUM:
        fails.append((k, "cited but missing in numbers.tex")); continue
    v = NUM[k]
    if k in BOOT_P:  # different bootstrap seed: require the same decision level
        got = parse(v); ref = BOOT_P[k]
        # bootstrap p-values carry Monte Carlo error (independent seed here): require the same decision at 0.05 and close values
        good = (got < 0.001 and ref < 0.001) or ((abs(got - ref) <= max(0.005, 0.5 * ref)) and ((got < 0.05) == (ref < 0.05)))
    elif k not in REF:
        skipped.append(k); continue
    else:
        ref = REF[k]
        if isinstance(ref, tuple):  # CI
            lo, hi = [float(x) for x in re.findall(r"-?[\d.]+", v)]
            good = abs(lo - ref[0]) < 0.003 and abs(hi - ref[1]) < 0.003
        elif isinstance(ref, list):
            got = [float(x) for x in v.split(",")]
            good = len(got) == len(ref) and np.allclose(got, ref, rtol=1e-3, atol=1e-4)
        elif isinstance(ref, str):
            good = v.replace("\\textbf{", "").replace("}", "") == ref
        else:
            got = parse(v)
            if isinstance(got, str):
                good = False
            elif "\\times10" in v:
                good = abs(got - ref) <= 0.051 * abs(ref) + 1e-15
            else:
                tol = 0.5 * 10 ** (-decimals(v)) + 1e-9
                good = abs(got - ref) <= tol
    if good:
        ok += 1
    else:
        fails.append((k, f"numbers.tex={v} recomputed={REF.get(k, BOOT_P.get(k))}"))
# ---------------------------------------------------------------- relational claims in the text (own recomputed values only)
# Each entry: (where in the paper, wording, condition). A failing claim counts as a FAIL.
R_ = lambda k: REF.get(k, BOOT_P.get(k))
GAS = {r["n"]: r["rounds"] for r in GR["runs"]}
warm = {n: float(np.mean([x["settle_direct"] for x in GAS[n][1:]])) for n in GAS}
root = {n: float(np.mean([x["root"] for x in GAS[n][1:]])) for n in GAS}
def breakeven(n, util):  # smallest budget (in evaluations) with mean CV error < mean OA error; None if none
    tag = "" if util == "acc" else "_loss"
    if n == 10:
        bs = [b for b in (20, 40, 80, 160, 320) if R_(f"agg_{util}_b{b}_cv") < R_(f"agg_{util}_b{b}_oa")]
        return (bs[0] if bs else None), [b for b in (20, 40, 80, 160, 320)]
    buds = [2 * n, 5 * n, 10 * n, 20 * n]
    bs = [b for b in buds if R_(f"scal_{n}_b{b}_cv{tag}") < R_(f"scal_{n}_oa{tag}")]
    return (bs[0] if bs else None), buds
def be_consistent(n, util):  # CV < OA at every budget from the break-even on, and CV >= OA below it
    tag = "" if util == "acc" else "_loss"; b0, buds = breakeven(n, util)
    cv = (lambda b: R_(f"agg_{util}_b{b}_cv")) if n == 10 else (lambda b: R_(f"scal_{n}_b{b}_cv{tag}"))
    oa = (lambda b: R_(f"agg_{util}_b{b}_oa")) if n == 10 else (lambda b: R_(f"scal_{n}_oa{tag}"))
    return all((cv(b) < oa(b)) == (b0 is not None and b >= b0) for b in buds)
reds = [R_(f"scal_{n}_b{b}_red{t}") for n in (50, 100) for b in (2 * n, 5 * n, 10 * n, 20 * n) for t in ("", "_loss")]
CLAIMS = [
    ("Intro contributions", "lowest error in all eight settings (B=80, accuracy)", R_("wins_acc_b80") == 8),
    ("Sec.6.2", "bootstrap rejects equality with every baseline and OA at B=80", R_("boot_acc_b80_maxp") < 0.05),
    ("Sec.6.2", "significant vs every baseline and OA from B=40 upward, both utilities", R_("boot_all_b40up_maxp") < 0.05),
    ("Sec.6.2", "at B=20 OA beats CV (accuracy)", R_("agg_acc_b20_oa") < R_("agg_acc_b20_cv")),
    ("Sec.6.2", "at B=20 CV slightly ahead of OA (cross-entropy)", R_("agg_loss_b20_cv") < R_("agg_loss_b20_oa")),
    ("Sec.6.2", "antithetic residual on par with CV at B=80 (|diff| <= 0.005)", abs(R_("agg_acc_b80_cv_anti") - R_("agg_acc_b80_cv")) <= 0.005),
    ("Sec.6.3", f"CV exact at every budget for the softmax-regression federation (accuracy; max rel. error {R_('sanity_lr_cv_err'):.2e}, "
     f"cross-entropy {max(float(np.max(r['err_cv'])) for k, r in G.items() if k[4] == 'lr' and k[0] == 'loss'):.2e}; float32 tolerance 1e-5)",
     R_("sanity_lr_cv_err") <= 1e-5),
    ("Sec.6.3", "local epochs: monotone growth in all 4 dataset-utility pairs", R_("sens_monotone") == 4),
    ("Sec.6.3/Fig.3", "CV lowest of all sampling estimators in all scalability cells", R_("scal_cvbest_count") == R_("scal_cells_total") == 16),
    ("Sec.6.3", "CV at 5n beats every baseline at 20n in all (n, utility) pairs", R_("scal_cv5n_beats_base20n") == R_("scal_pairs_total") == 4),
    ("Fig.3 caption", "CV well below the sampling baselines (min reduction over 16 cells >= 50%)", min(reds) >= 50),
    ("Fig.3 caption/Abstract/Sec.7", "OA below CV at every budget for n=100, accuracy (break-even > 20n)", breakeven(100, "acc")[0] is None),
    ("Sec.6.3/Sec.7", "break-even budgets consistent (CV<OA exactly from the break-even on), all n and utilities",
     all(be_consistent(n, u) for n in (10, 50, 100) for u in ("acc", "loss"))),
    ("Sec.7", "n=10 accuracy break-even is B=40", breakeven(10, "acc")[0] == 40),
    ("Abstract/Sec.7/Concl.", "break-even budget (evaluations) grows with n, both utilities",
     all((breakeven(10, u)[0] or 10**9) < (breakeven(50, u)[0] or 10**9) <= (breakeven(100, u)[0] or 10**9) for u in ("acc", "loss"))),
    ("Sec.6.4 heading", "surrogate cheap with ten clients (< B=80 evaluations on every dataset)", max(R_(f"tsur_equiv_{d}") for d in ("mnist", "fmnist", "cifar10", "adult")) < 80),
    ("Sec.6.4 heading", "surrogate dominates CV time with 100 clients (> 50% of the round)", R_("scal_tsur_100") > 0.5 * R_("scal_wall_100_cv")),
    ("Sec.6.4", "CV at B=80 beats every baseline at B=160 on all 4 datasets (time-charged)", R_("tm_cv_wins_all") == 4),
    ("Sec.6.4", "MC, Anti, Kernel, CV never violate budget balance", all(R_(f"effviol_{m}") == 0 for m in ("mc", "anti", "kernel", "cv"))),
    ("Sec.7", "CV matches the exact-SV AUROC (2 decimals), both utilities",
     all(round(R_(f"auroc_{u}_b80_cv"), 2) == round(R_(f"auroc_exact_{u}"), 2) for u in ("acc", "loss"))),
    ("Sec.5", "direct settlement grows linearly with n (per-client slope 10->50 vs 50->100 within 5%)",
     abs((warm[100] - warm[50]) / 50 - (warm[50] - warm[10]) / 40) <= 0.05 * (warm[50] - warm[10]) / 40),
    ("Sec.5", "Merkle root cost constant in n (within 1%)", (max(root.values()) - min(root.values())) <= 0.01 * min(root.values())),
]
for where, what, good in CLAIMS:
    if not good:
        fails.append((f"CLAIM [{where}]", what))
print(f"relational claims checked: {len(CLAIMS)}; failed: {sum(not g for _, _, g in CLAIMS)}")
for where, what, good in CLAIMS:
    print(f"  claim {'ok  ' if good else 'FAIL'} [{where}] {what}")
print(f"checked {ok + len(fails)} keys (cited in text/tables/figures: {len(CHECK)}); OK={ok}; FAIL={len(fails)}; not recomputed={len(skipped)}")
for k in skipped:
    print("  NOT RECOMPUTED:", k)
for k, msg in fails:
    print("  FAIL:", k, msg)
sys.exit(1 if fails or skipped else 0)
