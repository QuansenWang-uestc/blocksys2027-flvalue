"""Free-rider and noisy-client values (secondary analysis) on n = 10 federations with exact ground truth.
For every mixed federation, round, method (B = 5n, accuracy utility, all repetitions):
  err_fr  = |phi_hat_fr - phi_fr| / ||phi||   (free-rider's per-round error, normalised by the round's value norm)
  cum_neg = whether the free-rider's cumulative estimated value (sum over valued rounds) is <= 0, per repetition
  exact cumulative sign is reported as well.
Usage: an_fr.py <out.json> <bench json glob> [...]"""
import sys, os, json, glob, collections, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
outp = sys.argv[1]; files = sorted(set(sum([glob.glob(p) for p in sys.argv[2:]], [])))
M = ["calm", "oa_renorm", "oa_prop", "cv_old", "cvbeta_r", "mc_r", "kernel", "regmc", "owen_r", "gtg_r", "tmc_r", "gtg01_r"]
FIX = {"oa_renorm", "oa_prop"}
err = collections.defaultdict(lambda: collections.defaultdict(list)); cneg = collections.defaultdict(list); ex_neg = []
nfed = 0
for f in files:
    D = json.load(open(f)); tab = D[0]["file"]
    tp = [p for p in (os.path.join(os.path.dirname(f), "..", "tables", tab), os.path.join(os.path.dirname(f), "..", tab)) if os.path.exists(p)]
    if not tp:
        continue
    kind = list(np.load(tp[0], allow_pickle=True)["kind"])
    if "freerider" not in kind:
        continue
    nfed += 1; n = len(kind)
    cum = collections.defaultdict(float); cex = collections.defaultdict(float)
    for rec in D:
        if rec["utility"] != "acc":
            continue
        ex = np.array(rec["exact"]); nr = np.linalg.norm(ex)
        for i, k in enumerate(kind):
            if k in ("freerider", "noisy"):
                cex[i] += ex[i]
        for key, val in rec["est"].items():
            name, B, rep = key.split("|"); B = int(B)
            if name not in M or B != (0 if name in FIX else 5 * n):
                continue
            e = np.array(val[0])
            for i, k in enumerate(kind):
                if k in ("freerider", "noisy"):
                    err[k][name].append(abs(e[i] - ex[i]) / nr)
                    cum[(name, rep, i)] += e[i]
    for (name, rep, i), v in cum.items():
        if kind[i] == "freerider":
            cneg[name].append(float(v <= 0))
    ex_neg += [float(cex[i] <= 0) for i, k in enumerate(kind) if k == "freerider"]
res = {"n_fed": nfed, "exact_fr_cum_pos_count": int(sum(1 for x in ex_neg if x == 0.0)), "n_freeriders": len(ex_neg), "exact_fr_cum_nonpos": float(np.mean(ex_neg)) if ex_neg else None,
       "err": {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in err.items()},
       "fr_cum_nonpos": {m: float(np.mean(v)) for m, v in cneg.items()}, "fr_cum_count": {m: len(v) for m, v in cneg.items()}}
json.dump(res, open(outp, "w"), indent=1)
print("feds", nfed, "exact fr cum<=0:", res["exact_fr_cum_nonpos"])
for m in M:
    if m in res["err"].get("freerider", {}):
        print(f"{m:10s} fr_err {res['err']['freerider'][m]:.3f} noisy_err {res['err'].get('noisy', {}).get(m, float('nan')):.3f} fr_cum<=0 {res['fr_cum_nonpos'].get(m, float('nan')):.2f}")
