"""Per-round marginal ranges of the true game v and of the residual game r = v - s (exact, from full tables).
Output: results/summary/resid.json"""
import os, glob, json, numpy as np
from scipy.stats import spearmanr
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def marg_range(tab, n):
    masks = np.arange(1 << n); lo, hi = np.inf, -np.inf; mabs = 0.0
    for i in range(n):
        S = masks[(masks >> i) & 1 == 0]
        d = tab[S | (1 << i)] - tab[S]
        lo, hi = min(lo, d.min()), max(hi, d.max()); mabs = max(mabs, np.abs(d).max())
    return float(hi - lo), float(mabs)


out = {}
for f in sorted(glob.glob(os.path.join(ROOT, "results", "offline", "*.npz"))):
    d = np.load(f, allow_pickle=False); cfg = json.loads(str(d["cfg"])); n = cfg["n"]
    base = os.path.basename(f)[:-4]; util = str(d["utility"])
    gname = base[: -len("_" + util)]
    gpath = os.path.join(ROOT, "results", "games", gname + ".npz")
    norms = np.load(gpath)["norms"]
    V, S = d["vtab"].astype(np.float64), d["stab"].astype(np.float64)
    rows = []
    for t in range(V.shape[0]):
        rv, mv = marg_range(V[t], n); rr, mr = marg_range(V[t] - S[t], n)
        rows.append({"t": t, "range_v": rv, "range_r": rr, "maxabs_r": float(np.abs(V[t] - S[t]).max()),
                     "D2": float(norms[t].max() ** 2)})
    out[base] = {"dataset": cfg["dataset"], "model": cfg["model"], "scenario": cfg["scenario"], "seed": cfg["seed"],
                 "utility": util, "rows": rows}
json.dump(out, open(os.path.join(ROOT, "results", "summary", "resid.json"), "w"))
for util in ("acc", "loss"):
    ks = [k for k in out if out[k]["utility"] == util and out[k]["model"] != "lr"]
    ratio = [r["range_r"] / r["range_v"] for k in ks for r in out[k]["rows"] if r["range_v"] > 0]
    sp = [spearmanr([r["D2"] for r in out[k]["rows"]], [r["maxabs_r"] for r in out[k]["rows"]])[0] for k in ks]
    print(util, len(ks), "median range ratio r/v", np.median(ratio), "frac<1", np.mean(np.array(ratio) < 1), "mean spearman(D2,max|r|)", np.nanmean(sp))
