"""Confirmatory analysis (Round 3 pre-specification, experiments/prespec_r3.md).
Inputs: bench10 JSONs (n = 10, exact ground truth) and bench_live JSONs (n = 50/100, reference with variance correction).
For every federation f, method M, budget B, utility u: e_f(M,B,u) = mean over repetitions of the cumulative relative error
(reference-noise corrected for live runs: sqrt(max(||E-R||^2 - tr V, 0) / (||R||^2 - tr V))).
Group-level statistic: mean over federations. Strongest baseline at (group, B, u) = the baseline with the lowest group mean.
Ratio = mean_f e_f(CALM) / mean_f e_f(best baseline); paired bootstrap over federations (10,000 resamples, seed 0) for its 95% CI.
Computed for the primary per-round metric (mean of per-round relative errors) and for the cumulative metric; H1: ratio <= 0.9
and CI upper bound < 1 (primary: per_round | acc | B = 5n, see experiments/prespec_r3.md).
Usage: an_confirm.py <out.json> <group>=<glob> [<group>=<glob> ...]"""
import sys, json, glob, collections, numpy as np

BASELINES = ["oa_renorm", "oa_prop", "cv_old", "cvbeta_r", "mc_r", "tmc_r", "gtg_r", "gtg01_r", "kernel", "owen_r", "regmc"]
OURS = "calm"; ABL = ["calm_fitonly", "calm_noshrink", "calm_nosel", "cv_js"]
FIXED = {"oa_renorm", "oa_prop", "calm_fitonly"}


def fed_errors(path):
    """-> n, {(u, method, Bfactor): [per-rep cumulative errors]}, per-round dict likewise"""
    D = json.load(open(path)); out = collections.defaultdict(list); per = collections.defaultdict(list)
    if isinstance(D, list):   # bench10: list of round records, exact ground truth
        n = len(D[0]["exact"]); recs = D; live = False
    else:
        n = len(D["kind"]); recs = D["rows"]; live = True
    acc = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
    for rec in recs:
        ref = np.array(rec["ref"] if live else rec["exact"]); rv = np.array(rec["ref_var"]) if live else np.zeros(len(ref))
        for k, val in rec["est"].items():
            name, B, rep = k.split("|"); B = int(B); bf = B // n if B else 0; e = np.array(val[0])
            a = acc[(rec["utility"], name, bf, rep)]; a[0] = a[0] + e; a[1] = a[1] + ref; a[2] = a[2] + rv
            per[(rec["utility"], name, bf)].append(np.sqrt(max((e - ref) @ (e - ref) - rv.sum(), 0) / max(ref @ ref - rv.sum(), 1e-30)))
    for (u, name, bf, rep), (E, R, V) in acc.items():
        out[(u, name, bf)].append(np.sqrt(max((E - R) @ (E - R) - V.sum(), 0) / max(R @ R - V.sum(), 1e-30)))
    return n, out, per


def main():
    outp = sys.argv[1]; groups = {}
    for a in sys.argv[2:]:
        g, pat = a.split("=", 1); groups.setdefault(g, []).extend(sorted(glob.glob(pat)))
    rng = np.random.default_rng(0); res = {"groups": {}}
    for g, files in groups.items():
        feds = [fed_errors(f) for f in files]
        if not feds:
            continue
        cum = collections.defaultdict(list); pr = collections.defaultdict(list)
        keys = set().union(*[set(o.keys()) for _, o, _ in feds])
        for key in keys:
            for _, o, p in feds:
                cum[key].append(float(np.mean(o[key])) if key in o else np.nan)
                pr[key].append(float(np.mean(p[key])) if key in p else np.nan)
        G = {"files": [f.split("/")[-1] for f in files], "n_feds": len(files), "table": {}, "head2head": {}}
        for (u, name, bf), v in cum.items():
            G["table"][f"{u}|{name}|{bf}"] = {"cum_mean": float(np.nanmean(v)), "per_round_mean": float(np.nanmean(pr[(u, name, bf)])), "per_fed": v}
        for u in ("acc", "loss"):
            for bf in sorted(set(k[2] for k in cum if k[1] == OURS)):
                for metric, src in (("per_round", pr), ("cumulative", cum)):
                    cands = {}
                    for b in BASELINES:
                        key = (u, b, 0 if b in FIXED else bf)
                        if key in src and not np.any(np.isnan(src[key])):
                            cands[b] = np.array(src[key])
                    best = min(cands, key=lambda b: cands[b].mean())
                    ours = np.array(src[(u, OURS, bf)]); base = cands[best]; nf = len(ours)
                    ratio = ours.mean() / base.mean(); bs = []
                    for _ in range(10000):
                        ix = rng.integers(0, nf, nf); bs.append(ours[ix].mean() / base[ix].mean())
                    lo, hi = np.percentile(bs, [2.5, 97.5])
                    h1 = bool(ratio <= 0.90 and hi < 1.0)
                    G["head2head"][f"{metric}|{u}|{bf}"] = {"best_baseline": best, "calm": float(ours.mean()), "base": float(base.mean()),
                                                           "ratio": float(ratio), "ci95": [float(lo), float(hi)], "wins": int(np.sum(ours < base)),
                                                           "n": nf, "H1": h1}
                    print(f"[{g}] {metric:10s} {u:4s} B={bf:2d}n best={best:9s} CALM={ours.mean():.3f} base={base.mean():.3f} ratio={ratio:.3f} "
                          f"CI=[{lo:.3f},{hi:.3f}] wins={int(np.sum(ours < base))}/{nf} H1={h1}", flush=True)
        res["groups"][g] = G
    json.dump(res, open(outp, "w"), indent=1)


if __name__ == "__main__":
    main()
