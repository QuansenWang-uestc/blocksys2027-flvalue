"""Round 2: metrics for the local-epoch sensitivity runs (results/sens/offline) -> results/summary/sens.json.
Uses the same metric code as analyze.py, plus per-round residual/true marginal ranges and update norms."""
import os, glob, json, numpy as np
import analyze as A
from resid_analysis import marg_range
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = {}
for f in sorted(glob.glob(os.path.join(ROOT, "results", "sens", "offline", "*.npz"))):
    m = A.file_metrics(f)
    d = np.load(f, allow_pickle=False); cfg = json.loads(str(d["cfg"])); n = cfg["n"]
    V, S = d["vtab"].astype(np.float64), d["stab"].astype(np.float64)
    ratios = []
    for t in range(V.shape[0]):
        rv, _ = marg_range(V[t], n); rr, _ = marg_range(V[t] - S[t], n)
        if rv > 0:
            ratios.append(rr / rv)
    base = os.path.basename(f)[:-4]; util = str(d["utility"])
    g = np.load(os.path.join(ROOT, "results", "sens", "games", base[: -len("_" + util)] + ".npz"))
    m.update({"cfg": cfg, "utility": util, "range_ratio": ratios, "norm_mean": float(np.mean(g["norms"])),
              "test_acc_final": float(g["test_acc"][-1])})
    out[base] = m
json.dump(out, open(os.path.join(ROOT, "results", "summary", "sens.json"), "w"))
print("games", len(out))
