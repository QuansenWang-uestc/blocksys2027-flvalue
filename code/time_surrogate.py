"""Wall time of the surrogate part of CV-Shapley for n = 10 (surrogate table for all 2^n coalitions from cached
outputs + exact Shapley of the surrogate), vs. one real coalition evaluation. Output: results/summary/timing.json"""
import os, sys, glob, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(1)
from flv import games as GM
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = {}
for ds in ["mnist", "fmnist", "cifar10", "adult"]:
    gp = sorted(glob.glob(os.path.join(ROOT, "results", "games", f"{ds}_*_mixed_s0_*.npz")))[0]
    g = np.load(gp); n = 10; ts = []
    for t in range(5):
        t0 = time.time()
        st = GM.surrogate_table(g["z0"][t], g["zi"][t], g["w"], g["yval"], n, "acc")
        GM.exact_shapley(st, n)
        ts.append(time.time() - t0)
    out[ds] = {"surrogate_exact_s": float(np.median(ts)), "t_eval_s": float(np.mean(g["t_eval"])), "game": os.path.basename(gp)}
    print(ds, out[ds])
json.dump(out, open(os.path.join(ROOT, "results", "summary", "timing.json"), "w"), indent=1)
