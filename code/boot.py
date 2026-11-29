"""Paired bootstrap (over FL seed x repetition) of relerr_cum differences between baselines and CV."""
import json, sys, numpy as np


def paired(summary, keys, base, ours="cv", bidx=2, nboot=10000, seed=0):
    d = np.concatenate([np.array(summary[k][base]["relerr_cum"][min(bidx, len(summary[k][base]["relerr_cum"]) - 1)])
                        - np.array(summary[k][ours]["relerr_cum"][bidx]) for k in keys])
    rng = np.random.default_rng(seed); bs = rng.choice(d, size=(nboot, len(d)), replace=True).mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = 2 * min(np.mean(bs <= 0), np.mean(bs >= 0))  # two-sided bootstrap p-value
    return float(d.mean()), float(lo), float(hi), max(float(p), 1.0 / nboot)


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.zeros(m); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj


if __name__ == "__main__":
    s = json.load(open(sys.argv[1])); util = sys.argv[2]; bidx = int(sys.argv[3])
    keys = [k for k in s if k.endswith("_" + util)]
    bases = ["mc", "anti", "tmc", "gtg", "gtg01", "kernel", "oa", "loo"]
    res = [paired(s, keys, b, bidx=bidx) for b in bases]
    adj = holm(np.array([r[3] for r in res]))
    for b, r, a in zip(bases, res, adj):
        print(f"{b:7s} diff(base-cv)={r[0]:.4f} CI=[{r[1]:.4f},{r[2]:.4f}] p={r[3]:.4g} holm={a:.4g}")
