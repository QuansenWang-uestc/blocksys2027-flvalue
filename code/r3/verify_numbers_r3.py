"""Independent recomputation of the paper's numbers (Round 3).
Re-derives every held-out table cell, every head-to-head statistic (except the bootstrap CI, which is re-run with the
same seed) and every gas key directly from the raw result files, with code that does not import an_confirm.py or
write_numbers_r3.py, and compares with manuscript/numbers.tex. Also checks the relational claims made in the text.
Exit code 1 on any mismatch."""
import os, re, sys, json, glob, math, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HO = os.path.join(ROOT, "results", "heldout")
NUM = {}
for line in open(os.path.join(ROOT, "manuscript", "numbers.tex")):
    m = re.match(r"\\defres\{([^}]*)\}\{(.*)\} %", line)
    if m:
        NUM[m.group(1)] = m.group(2)
fails = []; checked = 0


def cmp(key, val, fmt):
    global checked
    if key not in NUM:
        return
    checked += 1
    s = fmt(val)
    if NUM[key] != s:
        fails.append(f"{key}: paper {NUM[key]} recomputed {s}")


GROUPS = {"A": [os.path.join(HO, "bench", f"lgK_{d}_*.json") for d in ("fmnist", "mnist", "cifar10", "adult", "svhn")],
          "B": [os.path.join(HO, "bench", "lgK_cifar10_r18m_*.json")],
          "C": [os.path.join(HO, "live", "live_*.json")]}
BASE = ["oa_renorm", "oa_prop", "cv_old", "cvbeta_r", "mc_r", "tmc_r", "gtg_r", "gtg01_r", "kernel", "owen_r", "regmc"]
FIX = ("oa_renorm", "oa_prop", "calm_fitonly")


def relerr(e, r, v):
    num = float(np.sum((e - r) ** 2)) - v; den = float(np.sum(r ** 2)) - v
    return math.sqrt(max(num, 0.0) / max(den, 1e-30))


def federation(path):
    D = json.load(open(path))
    if isinstance(D, dict):
        rows, n, live = D["rows"], len(D["kind"]), True
    else:
        rows, n, live = D, len(D[0]["exact"]), False
    per = {}; sums = {}
    for row in rows:
        r = np.asarray(row["ref"] if live else row["exact"], dtype=float)
        v = float(np.sum(row["ref_var"])) if live else 0.0
        for k, val in row["est"].items():
            name, B, rep = k.split("|")
            bf = int(B) // n
            e = np.asarray(val[0], dtype=float)
            per.setdefault((row["utility"], name, bf), []).append(relerr(e, r, v))
            s = sums.setdefault((row["utility"], name, bf, rep), [0.0, 0.0, 0.0])
            s[0] = s[0] + e; s[1] = s[1] + r; s[2] += v
    cum = {}
    for (u, name, bf, rep), (E, R, V) in sums.items():
        cum.setdefault((u, name, bf), []).append(relerr(E, R, V))
    return {k: float(np.mean(x)) for k, x in per.items()}, {k: float(np.mean(x)) for k, x in cum.items()}


f3 = lambda x: f"{x:.3f}" if x < 10 else f"{x:.1f}"
summary = {}
OA_BEATS = {}
for g, pats in GROUPS.items():
    files = sorted(set(sum([glob.glob(p) for p in pats], [])))
    if g == "A":
        files = [f for f in files if "_r18m_" not in f]
    if not files:
        continue
    feds = [federation(f) for f in files]
    for mk, idx in (("pr", 0), ("cum", 1)):
        for u in ("acc", "loss"):
            means = {}
            for name in BASE + ["calm", "calm_fitonly", "calm_noshrink", "calm_nosel", "cv_js"]:
                for bf in (3, 5, 10, 20):
                    key = (u, name, 0 if name in FIX else bf)
                    vals = [fd[idx][key] for fd in feds if key in fd[idx]]
                    if len(vals) != len(feds):
                        continue
                    m = float(np.mean(vals)); means[(name, bf)] = (m, np.array(vals))
                    cmp(f"tab_{g}_{mk}_{u}_{name.replace('_', '')}_{bf}n", m, f3)
            for bf in (3, 5, 10, 20):
                if ("calm", bf) not in means:
                    continue
                cands = {b: means[(b, bf)] for b in BASE if (b, bf) in means}
                best = min(cands, key=lambda b: cands[b][0])
                ours, base = means[("calm", bf)][1], cands[best][1]
                ratio = ours.mean() / base.mean()
                pre = f"ho{g}_{'cum_' if mk == 'cum' else ''}"
                cmp(pre + f"calm_{u}_{bf}n", ours.mean(), lambda x: f"{x:.3f}")
                cmp(pre + f"base_{u}_{bf}n", base.mean(), lambda x: f"{x:.3f}")
                cmp(pre + f"basename_{u}_{bf}n", best, lambda x: x.replace("_", "\\_"))
                cmp(pre + f"ratio_{u}_{bf}n", ratio, lambda x: f"{x:.2f}")
                cmp(pre + f"red_{u}_{bf}n", 100 * (1 - ratio), lambda x: f"{x:.0f}")
                cmp(pre + f"wins_{u}_{bf}n", (int(np.sum(ours < base)), len(ours)), lambda x: f"{x[0]}/{x[1]}")
                summary[(g, mk, u, bf)] = (ratio, best)
                samplers = [b for b in BASE if b not in ("oa_renorm", "oa_prop") and (b, bf) in means]
                oa = min(means[(b, bf)][0] for b in ("oa_renorm", "oa_prop") if (b, bf) in means)
                OA_BEATS[(g, mk, u, bf)] = all(oa < means[(b, bf)][0] for b in samplers)


# secondary breakdowns: per (group, dataset, scenario, n) cell, n=50 / n=100, SVHN (independent of write_numbers_r3.py)
CELLS = {}
for f in sorted(glob.glob(os.path.join(HO, "bench", "lgK_*.json"))):
    b = os.path.basename(f)[:-5].split("_")
    if b[2] == "r18m":
        CELLS.setdefault(("B", "r18", b[3], 10), []).append(f)
    else:
        CELLS.setdefault(("A", b[1], b[2], 10), []).append(f)
for f in sorted(glob.glob(os.path.join(HO, "live", "live_*.json"))):
    b = os.path.basename(f)[:-5].split("_")
    CELLS.setdefault(("C", b[1], b[2], int(b[3].lstrip("n"))), []).append(f)
FEDPR = {f: federation(f)[0] for v in CELLS.values() for f in v}
def cm(files, u, name, bf):
    return float(np.mean([FEDPR[f][(u, name, 0 if name in FIX else bf)] for f in files]))
for u in ("acc", "loss"):
    for bf in (3, 5, 10, 20):
        w = sum(1 for files in CELLS.values() if all(cm(files, u, "calm", bf) < cm(files, u, b, bf) for b in BASE))
        cmp(f"cells_calmbest_{u}_{bf}n", w, str)
cmp("cells_total", len(CELLS), str)
for nn in (50, 100):
    files = [f for k, v in CELLS.items() if k[0] == "C" and k[3] == nn for f in v]
    for name in ("calm", "oa_renorm", "calm_fitonly"):
        for u in ("acc", "loss"):
            cmp(f"hoC{nn}_{name.replace('_', '')}_{u}_5n", cm(files, u, name, 5), lambda x: f"{x:.3f}")
files = [f for k, v in CELLS.items() if k[0] == "A" and k[1] == "svhn" for f in v]
for name in ("calm", "oa_renorm"):
    cmp(f"hoAsvhn_{name.replace('_', '')}_acc_5n", cm(files, "acc", name, 5), lambda x: f"{x:.3f}")


# time-matched keys (independent of an_time_ho.py): B = evaluations x measured t_eval + measured overhead; C100 = measured wall time
def tm_points_B():
    pts = {}
    tes = []
    for f in sorted(glob.glob(os.path.join(HO, "bench", "lgK_cifar10_r18m_*.json"))):
        te = float(np.mean(np.load(os.path.join(HO, "tables", os.path.basename(f)[:-5] + ".npz"))["t_eval"])); tes.append(te)
        for row in json.load(open(f)):
            if row["utility"] != "acc":
                continue
            ex = np.asarray(row["exact"], dtype=float)
            for k, val in row["est"].items():
                name, B, rep = k.split("|")
                q = pts.setdefault((name, int(B)), [[], []])
                q[0].append(val[1] * te + (val[2] if len(val) > 2 else 0.0))
                q[1].append(float(np.linalg.norm(np.asarray(val[0], dtype=float) - ex) / np.linalg.norm(ex)))
    return {k: (float(np.mean(a)), float(np.mean(b))) for k, (a, b) in pts.items()}, 1000 * float(np.mean(tes))
def tm_points_C():
    tpts = {}; epts = {}
    for f in sorted(glob.glob(os.path.join(HO, "live", "live_*_n100_*.json"))):
        D = json.load(open(f))
        for row in D["rows"]:
            if row["utility"] != "acc":
                continue
            r = np.asarray(row["ref"], dtype=float); v = float(np.sum(row["ref_var"]))
            for k, val in row["est"].items():
                name, B, rep = k.split("|")
                epts.setdefault((name, int(B)), []).append(relerr(np.asarray(val[0], dtype=float), r, v))
                if val[2] is not None:
                    tpts.setdefault((name, int(B)), []).append(val[2])
    return {k: (float(np.mean(tpts[k])), float(np.mean(epts[k]))) for k in tpts}
SAMP = ["cv_old", "cvbeta_r", "mc_r", "tmc_r", "gtg_r", "gtg01_r", "kernel", "owen_r", "regmc"]
for gk, (P, n) in (("B", (tm_points_B()[0], 10)), ("Ch", (tm_points_C(), 100))):
    t1 = lambda x: f"{x:.1f}"
    for bf, tag in ((3, "calm3"), (5, "calm5"), (20, "calm20")):
        if ("calm", bf * n) in P:
            cmp(f"tm_{gk}_{tag}_t", P[("calm", bf * n)][0], t1); cmp(f"tm_{gk}_{tag}_e", P[("calm", bf * n)][1], lambda x: f"{x:.3f}")
    if ("oa_renorm", 0) in P:
        cmp(f"tm_{gk}_oa_t", P[("oa_renorm", 0)][0], t1); cmp(f"tm_{gk}_oa_e", P[("oa_renorm", 0)][1], lambda x: f"{x:.3f}")
    best = min((s_ for s_ in SAMP if (s_, 20 * n) in P), key=lambda s_: P[(s_, 20 * n)][1])
    cmp(f"tm_{gk}_best20_name", best, lambda x: x.replace("_", "\\_"))
    cmp(f"tm_{gk}_best20_t", P[(best, 20 * n)][0], t1); cmp(f"tm_{gk}_best20_e", P[(best, 20 * n)][1], lambda x: f"{x:.3f}")
    cmp(f"tm_{gk}_speedup", P[(best, 20 * n)][0] / P[("calm", 5 * n)][0], t1)
cmp("tm_B_teval_ms", tm_points_B()[1], lambda x: f"{x:.0f}")
_ov = [val[2] for f in sorted(glob.glob(os.path.join(HO, "bench", "lgK_cifar10_r18m_*.json"))) for row in json.load(open(f))
       for k, val in row["est"].items() if k.split("|")[0] == "calm" and len(val) > 2]
cmp("tm_B_overhead", float(np.mean(_ov)), lambda x: f"{x:.2f}")

# gas
G = json.load(open(os.path.join(ROOT, "results", "chain", "gas_calm.json")))
gi = lambda x: f"{int(round(x)):,}".replace(",", "{,}")
for r in G["runs"]:
    n = r["n"]
    for key, val in (("commit", r["commit_round"]), ("post", r["post_estimate"]), ("finalize", r["finalize"]), ("fraudperm", r["fraud_perm"]),
                     ("fraudcell", r["fraud_cell"]), ("deploy", r["deploy"]), ("nonce", r["commit_nonce_mean"] + r["reveal_nonce_mean"])):
        cmp(f"gas_{key}_{n}", val, gi)
    if "fraud_set" in r:
        cmp(f"gas_fraudset_{n}", r["fraud_set"], gi)

# relational claims in the text
claims = []
if ("A", "pr", "acc", 5) in summary:
    reds = [100 * (1 - summary[(g, "pr", "acc", 5)][0]) for g in "ABC" if (g, "pr", "acc", 5) in summary]
    cmp("ho_red_min", min(reds), lambda x: f"{x:.0f}"); cmp("ho_red_max", max(reds), lambda x: f"{x:.0f}")
    for g in "ABC":
        if (g, "pr", "acc", 5) in summary:
            claims.append((f"group {g}: CALM ratio <= 0.90 at the primary setting", summary[(g, "pr", "acc", 5)][0] <= 0.90))
    # intro: renormalized OA is the strongest baseline in every group at B = 5n (per-round, acc)
    claims.append(("intro: renormalized OA (add. or prop.) is the strongest baseline at B=5n in every group",
                   all(summary[(g, "pr", "acc", 5)][1] in ("oa_renorm", "oa_prop") for g in "ABC" if (g, "pr", "acc", 5) in summary)))
for bf in (3, 5):
    ks = [k for k in OA_BEATS if k[2] == "acc" and k[1] == "pr" and k[3] == bf]
    if ks:
        claims.append((f"intro: renormalized OA beats every sampling baseline at B={bf}n (per-round, acc) in every group", all(OA_BEATS[k] for k in ks)))
def tv(k):
    return float(NUM[k])
if "tab_C_pr_acc_calmfitonly_5n" in NUM:
    claims.append(("results: in group C, fit-only CALM <= full CALM at 3n and 5n (acc, per-round)",
                   tv("tab_C_pr_acc_calmfitonly_5n") <= tv("tab_C_pr_acc_calm_5n") and tv("tab_C_pr_acc_calmfitonly_3n") <= tv("tab_C_pr_acc_calm_3n")))
    claims.append(("results: in groups A and B, full CALM < fit-only CALM at 5n, 10n, 20n (acc, per-round)",
                   all(tv(f"tab_{g}_pr_acc_calm_{b}n") < tv(f"tab_{g}_pr_acc_calmfitonly_{b}n") for g in "AB" for b in (5, 10, 20))))
    claims.append(("results: fit-only CALM beats renormalized OA in every group (acc and loss, per-round)",
                   all(tv(f"tab_{g}_pr_{u}_calmfitonly_5n") < tv(f"tab_{g}_pr_{u}_oarenorm_5n") for g in "ABC" for u in ("acc", "loss"))))
    claims.append(("results: no-shrink CALM is worse than CALM at every budget and group (acc, per-round)",
                   all(tv(f"tab_{g}_pr_acc_calmnoshrink_{b}n") > tv(f"tab_{g}_pr_acc_calm_{b}n") for g in "ABC" for b in (3, 5, 10, 20))))
    claims.append(("results: CALM beats its strongest baseline in all 8 per-round (utility, budget) settings of every group",
                   all(tv(f"ho{g}_ratio_{u}_{b}n") < 1 for g in "ABC" for u in ("acc", "loss") for b in (3, 5, 10, 20))))
    claims.append(("results: group B cumulative CE ratio > 1 at 3n, 5n, 10n (reported as unfavourable)",
                   all(tv(f"hoB_cum_ratio_loss_{b}n") > 1 for b in (3, 5, 10))))
if "abl_noshrink_factor_max" in NUM:
    cmp("abl_noshrink_factor_max", max(tv(f"tab_{g}_pr_acc_calmnoshrink_3n") / tv(f"tab_{g}_pr_acc_calm_3n") for g in "ABC"), lambda x: f"{x:.1f}")
    cmp("abl_C_absdiff_max", max(abs(tv(f"tab_C_pr_acc_calm_{b}n") - tv("tab_C_pr_acc_calmfitonly_5n")) for b in (3, 5, 10, 20)), lambda x: f"{x:.3f}")
    claims.append(("abl: no target choice raises error in A and B at 5n; |diff| <= 0.005 in C", tv("tab_A_pr_acc_calmnosel_5n") > tv("tab_A_pr_acc_calm_5n") and tv("tab_B_pr_acc_calmnosel_5n") > tv("tab_B_pr_acc_calm_5n") and abs(tv("tab_C_pr_acc_calmnosel_5n") - tv("tab_C_pr_acc_calm_5n")) <= 0.005))
    claims.append(("abl: OA-CV+JS worse than CALM in every group at 5n and 20n", all(tv(f"tab_{g}_pr_acc_cvjs_{b}n") > tv(f"tab_{g}_pr_acc_calm_{b}n") for g in "ABC" for b in (5, 20))))
    claims.append(("abl: C full CALM worse than fit-only at 3n,5n and better at 10n,20n", all(tv(f"tab_C_pr_acc_calm_{b}n") > tv("tab_C_pr_acc_calmfitonly_5n") for b in (3, 5)) and all(tv(f"tab_C_pr_acc_calm_{b}n") < tv("tab_C_pr_acc_calmfitonly_5n") for b in (10, 20))))
    claims.append(("time: OA error > CALM 5n error and OA faster (B and C100)", tv("tm_B_oa_e") > tv("tm_B_calm5_e") and tv("tm_Ch_oa_e") > tv("tm_Ch_calm5_e") and tv("tm_B_oa_t") < tv("tm_B_calm5_t") and tv("tm_Ch_oa_t") < tv("tm_Ch_calm5_t")))
    claims.append(("size: OA error grows more than CALM's from n=50 to n=100", tv("hoC100_oarenorm_acc_5n") - tv("hoC50_oarenorm_acc_5n") > tv("hoC100_calm_acc_5n") - tv("hoC50_calm_acc_5n")))
    claims.append(("fr: CALM free-rider error lowest of calm/oa/cvold/mc/oaprop", tv("fr_err_calm") < min(tv("fr_err_oarenorm"), tv("fr_err_cvold"), tv("fr_err_mcr"), tv("fr_err_oaprop"))))
    claims.append(("results: A OA-CV at 20n still above CALM at 5n", tv("hoA_base_acc_20n") > tv("hoA_calm_acc_5n")))
exec(open(os.path.join(ROOT, "code", "r4", "verify_r4_part.py")).read())
exec(open(os.path.join(ROOT, "code", "r4", "verify_r5_part.py")).read())
exec(open(os.path.join(ROOT, "code", "r5", "verify_r6_part.py")).read())
for txt, ok in claims:
    checked += 1
    print(("  claim ok   " if ok else "  CLAIM FAIL ") + txt)
    if not ok:
        fails.append("claim: " + txt)
print(f"checked {checked} numbers/claims, {len(fails)} failures")
for f in fails:
    print("FAIL", f)
sys.exit(1 if fails else 0)
