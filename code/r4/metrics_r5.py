"""POST-HOC settlement-oriented metrics on the stored held-out estimates (no new runs; the confirmatory test is unchanged).
For each group (A, B: n = 10, exact values; C: n = 50/100, Monte Carlo reference), utility and budget B = 5n:
  per_round_mean : mean over rounds of ||e - phi|| / ||phi|| (the pre-specified per-round metric; noise-corrected in C)
  per_round_med  : median over rounds of the same ratio (per federation, then mean over federations)
  pooled         : sqrt(sum_t ||e_t - phi_t||^2 / sum_t ||phi_t||^2) per federation (noise-corrected in C): not dominated
                   by rounds with small ||phi_t||
  moved          : value moved, sum_t 1/2 ||e_t - phi_t||_1 / sum_t ||phi_t||_1 (share of the value mass assigned to the wrong
                   clients; normalised by ||phi_t||_1, not by |v_t(N) - v_t(0)|, because values have mixed signs and the gain of a
                   late round can be near 0; in C it includes the reference's own Monte Carlo error)
  spearman       : mean per-round Spearman correlation between e_t and phi_t
CALM vs renormalised OA (the strongest baseline at 5n in every group): ratio of group means, paired bootstrap 95% CI over
federations (10,000 resamples, seed 0), wins.  Also:
  ref_rel_se     : group C, relative standard error of the reference, sqrt(tr V_t) / ||phi_t|| (mean and max over rounds)
  bias_by_type   : accuracy utility, B = 5n: per-client cumulative signed error sum_t (e_t,i - phi_t,i) over the stored
                   rounds, as a share of sum_t ||phi_t||_1, averaged by client type; worst client |.|
  budget_curve   : group C, per-round error of CALM, CALM without shrinkage (c = 1, unbiased), the fit alone and OA-CV+JS at
                   B = 3n..20n (from confirm.json)
  carry_forward  : cross-round baseline: the previous stored round's value vector (exact / reference), additively
                   renormalised to the current gain (stored rounds are 2 (C) or 4 (A, B) training rounds apart)
  pred_B         : predictive check (posthoc_r4/predcheck_ho.json) split by model: logit R^2 vs OA and mean |v - vhat| (CE)
Usage: metrics_r5.py <out.json>"""
import sys, os, json, glob, collections, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
H = os.path.join(ROOT, "results", "heldout")
GROUPS = {"A": [f for f in sorted(glob.glob(H + "/bench/lgK_*.json")) if "r18m" not in f],
          "B": sorted(glob.glob(H + "/bench/lgK_cifar10_r18m_*.json")), "C": sorted(glob.glob(H + "/live/live_*.json"))}
METHODS = ["calm", "oa_renorm", "calm_fitonly", "calm_noshrink", "cv_js"]


def _avgrank(x):
    """ranks 0..n-1, ties get their average rank"""
    x = np.asarray(x); u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    return (start + (cnt - 1) / 2.0)[inv]


def spearman(a, b):
    return float(np.corrcoef(_avgrank(a), _avgrank(b))[0, 1])


def load(path):
    D = json.load(open(path))
    if isinstance(D, list):
        recs = D; n = len(D[0]["exact"]); live = False
        kind = list(np.load(os.path.join(H, "tables", os.path.basename(path).replace(".json", ".npz")))["kind"])
    else:
        recs = D["rows"]; n = len(D["kind"]); live = True; kind = D["kind"]
    return recs, n, live, [str(k) for k in kind]


def fed_metrics(path):
    recs, n, live, kind = load(path)
    out = {}
    for u in ("acc", "loss"):
        R = [r for r in recs if r["utility"] == u]; R.sort(key=lambda r: r["round"])
        refs = [np.array(r["ref"] if live else r["exact"]) for r in R]
        rvs = [np.array(r["ref_var"]) if live else np.zeros(n) for r in R]
        gains = [float(x.sum()) for x in refs]
        for m in METHODS:
            bkey = 0 if m in ("calm_fitonly", "oa_renorm") else 5 * n
            reps = sorted({k.split("|")[2] for r in R for k in r["est"] if k.startswith(m + "|%d|" % bkey)})
            if not reps:
                continue
            per, med, pooled, moved, sp = [], [], [], [], []
            cum = []
            for rep in reps:
                E = [np.array(r["est"]["%s|%d|%s" % (m, bkey, rep)][0]) for r in R]
                rr = [np.sqrt(max((e - f) @ (e - f) - v.sum(), 0) / max(f @ f - v.sum(), 1e-30)) for e, f, v in zip(E, refs, rvs)]
                per.append(np.mean(rr)); med.append(np.median(rr))
                num = sum((e - f) @ (e - f) - v.sum() for e, f, v in zip(E, refs, rvs)); den = sum(f @ f - v.sum() for f, v in zip(refs, rvs))
                pooled.append(np.sqrt(max(num, 0) / den))
                moved.append(sum(0.5 * np.abs(e - f).sum() for e, f in zip(E, refs)) / sum(np.abs(f).sum() for f in refs))
                sp.append(np.mean([spearman(e, f) for e, f in zip(E, refs)]))
                cum.append(sum(e - f for e, f in zip(E, refs)) / sum(np.abs(f).sum() for f in refs))
            out[(u, m)] = {"per_round_mean": float(np.mean(per)), "per_round_med": float(np.mean(med)), "pooled": float(np.mean(pooled)),
                           "moved": float(np.mean(moved)), "spearman": float(np.mean(sp)), "cum_signed": np.mean(cum, 0)}
        # carry-forward of the previous stored round
        cf = []
        for t in range(1, len(refs)):
            e = refs[t - 1] + (gains[t] - gains[t - 1]) / n; f = refs[t]; v = rvs[t] + rvs[t - 1]
            cf.append(np.sqrt(max((e - f) @ (e - f) - v.sum(), 0) / max(f @ f - rvs[t].sum(), 1e-30)))
        out[(u, "carry_forward")] = {"per_round_mean": float(np.mean(cf))}
        # CALM on the same rounds (t >= 1) for the carry-forward comparison
        reps = sorted({k.split("|")[2] for r in R for k in r["est"] if k.startswith("calm|%d|" % (5 * n))})
        c1 = []
        for rep in reps:
            E = [np.array(r["est"]["calm|%d|%s" % (5 * n, rep)][0]) for r in R]
            c1.append(np.mean([np.sqrt(max((e - f) @ (e - f) - v.sum(), 0) / max(f @ f - v.sum(), 1e-30)) for e, f, v in list(zip(E, refs, rvs))[1:]]))
        out[(u, "calm_t1")] = {"per_round_mean": float(np.mean(c1))}
        if live:
            se = [np.sqrt(v.sum()) / np.linalg.norm(f) for f, v in zip(refs, rvs)]
            out[(u, "ref")] = {"rel_se_mean": float(np.mean(se)), "rel_se_max": float(np.max(se))}
    return out, kind, n


def main():
    rng = np.random.default_rng(0); res = {}
    for g, files in GROUPS.items():
        F = [fed_metrics(f) for f in files]; G = {"n_feds": len(F)}
        for u in ("acc", "loss"):
            tab = {}
            for m in METHODS + ["carry_forward", "calm_t1"]:
                if all((u, m) in o for o, _, _ in F):
                    tab[m] = {k: float(np.mean([o[(u, m)][k] for o, _, _ in F])) for k in F[0][0][(u, m)] if k != "cum_signed"}
            h2h = {}
            for k in ("per_round_mean", "per_round_med", "pooled", "moved", "spearman"):
                a = np.array([o[(u, "calm")][k] for o, _, _ in F]); b = np.array([o[(u, "oa_renorm")][k] for o, _, _ in F]); nf = len(a)
                bs = [a[ix].mean() / b[ix].mean() for ix in (rng.integers(0, nf, nf) for _ in range(10000))]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                better = (a > b) if k == "spearman" else (a < b)
                h2h[k] = {"calm": float(a.mean()), "oa": float(b.mean()), "ratio": float(a.mean() / b.mean()), "ci95": [float(lo), float(hi)],
                          "wins": int(better.sum()), "n": nf}
            G[u] = {"table": tab, "calm_vs_oa": h2h}
            if g == "C":
                G[u]["ref"] = {"rel_se_mean": float(np.mean([o[(u, "ref")]["rel_se_mean"] for o, _, _ in F])),
                               "rel_se_max": float(np.max([o[(u, "ref")]["rel_se_max"] for o, _, _ in F]))}
        # bias by client type (acc, 5n)
        bt = {}
        for m in ("calm", "oa_renorm", "calm_fitonly"):
            per_type = collections.defaultdict(list); worst = []
            for o, kind, n in F:
                c = o[("acc", m)]["cum_signed"]; worst.append(float(np.max(np.abs(c))))
                for i, k in enumerate(kind):
                    per_type[k].append(float(c[i]))
            bt[m] = {k: {"mean": float(np.mean(v)), "n_clients": len(v)} for k, v in per_type.items()}
            bt[m]["worst_mean_over_feds"] = float(np.mean(worst)); bt[m]["worst_max"] = float(np.max(worst))
        G["bias_by_type"] = bt
        res[g] = G
        for u in ("acc", "loss"):
            print(g, u, {k: (round(v["calm"], 3), round(v["oa"], 3), round(v["ratio"], 3), [round(x, 2) for x in v["ci95"]], v["wins"]) for k, v in G[u]["calm_vs_oa"].items()})
            print("   carry_forward", round(G[u]["table"]["carry_forward"]["per_round_mean"], 3), "calm same rounds", round(G[u]["table"]["calm_t1"]["per_round_mean"], 3),
                  {m: round(G[u]["table"][m]["per_round_mean"], 3) for m in METHODS if m in G[u]["table"]}, G[u].get("ref"))
        print("   bias", json.dumps(bt))
    # predictive check by model
    P = json.load(open(os.path.join(H, "posthoc_r4", "predcheck_ho.json")))
    pr = {}
    for lab, sel in (("B", lambda f: "r18m" in f), ("A", lambda f: "r18m" not in f)):
        S = [p for p in P if sel(p["file"])]
        pr[lab] = {"logitR2_calm": float(np.mean([p["logitR2"]["calm"]["pooled"] for p in S])),
                   "loss_abs": {k: float(np.mean([p["abs"]["loss"][k]["pooled"] for p in S])) for k in ("oa", "calm", "sccurv", "calm_orac", "full2_orac")},
                   "acc_abs": {k: float(np.mean([p["abs"]["acc"][k]["pooled"] for p in S])) for k in ("oa", "calm", "sccurv", "calm_orac", "full2_orac")}}
    res["pred"] = pr; print(json.dumps(pr))
    C = json.load(open(os.path.join(H, "confirm.json")))["groups"]
    bc = {}
    for g in ("A", "B", "C"):
        T = C[g]["table"]
        bc[g] = {u: {m: {bf: T["%s|%s|%d" % (u, m, bf)]["per_round_mean"] for bf in (3, 5, 10, 20) if "%s|%s|%d" % (u, m, bf) in T}
                     for m in ("calm", "calm_noshrink", "cv_js", "oa_renorm", "calm_fitonly")} for u in ("acc", "loss")}
        for u in ("acc", "loss"):
            for m in ("oa_renorm", "calm_fitonly"):
                bc[g][u][m] = T["%s|%s|0" % (u, m)]["per_round_mean"]
    res["budget_curve"] = bc; print(json.dumps(bc["C"]))
    json.dump(res, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
