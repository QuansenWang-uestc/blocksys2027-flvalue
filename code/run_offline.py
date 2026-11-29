"""Run every estimator on recorded per-round games (table lookups, 'generate once, evaluate many times').
Usage: python run_offline.py <game.npz> [<game.npz> ...]   -> results/offline/<game>_<utility>.npz"""
import sys, os, json, time, zlib, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))
from flv import games as GM, estimators as E

BUDGETS = [20, 40, 80, 160, 320]
REPS = int(os.environ.get("REPS", "30"))
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "offline")
os.makedirs(OUT, exist_ok=True)


def process(path, utility):
    g = np.load(path, allow_pickle=False)
    cfg = json.loads(str(g["cfg"])); n = cfg["n"]; T = g["vacc"].shape[0]
    tag = os.path.basename(path)[:-4] + "_" + utility
    out = os.path.join(OUT, tag + ".npz")
    if os.path.exists(out):
        print("cached", out, flush=True); return out
    t0 = time.time()
    V = g["vacc"] if utility == "acc" else g["vloss"]
    exact = np.zeros((T, n)); phis = np.zeros((T, n)); stabs = []
    for t in range(T):
        st = GM.surrogate_table(g["z0"][t], g["zi"][t], g["w"], g["yval"], n, utility)
        stabs.append(st)
        exact[t] = GM.exact_shapley(V[t].astype(np.float64), n)
        phis[t] = GM.exact_shapley(st, n)
    stabs = np.array(stabs)
    sing = np.array([1 << i for i in range(n)])
    sing_gap = float(np.max(np.abs(stabs[:, sing] - V[:, sing])))
    res = {"exact": exact, "phi_s": phis, "gain": V[:, -1] - V[:, 0], "stab": stabs, "vtab": V,
           "sing_gap": sing_gap, "budgets": np.array(BUDGETS)}
    names = list(E.METHODS) + list(E.FIXED)
    for mi, name in enumerate(names):
        fixed = name in E.FIXED
        bl = [0] if fixed else BUDGETS
        est = np.zeros((len(bl), REPS if not fixed else 1, T, n)); cnt = np.zeros((len(bl), REPS if not fixed else 1, T))
        for bi, B in enumerate(bl):
            for r in range(est.shape[1]):
                for t in range(T):
                    G = GM.TableGame(V[t].astype(np.float64), stabs[t], n, phis[t])
                    rng = np.random.default_rng([cfg["seed"], zlib.crc32(name.encode()), B, r, t, 7])
                    fn = E.FIXED[name] if fixed else E.METHODS[name]
                    est[bi, r, t] = fn(G, B, rng); cnt[bi, r, t] = G.count
        res["est_" + name] = est; res["cnt_" + name] = cnt
        print(f"{tag} {name} done {time.time()-t0:.0f}s", flush=True)
    tmp = out[:-4] + ".tmp.npz"  # atomic write (round 2)
    np.savez_compressed(tmp, **res, cfg=json.dumps(cfg), kind=g["kind"], utility=utility); os.replace(tmp, out)
    print("saved", out, f"{time.time()-t0:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    files = sys.argv[1:]
    shard = int(os.environ.get("SHARD", "0")); nshard = int(os.environ.get("NSHARD", "1"))
    jobs = [(f, u) for f in files for u in ("acc", "loss")]
    for k, (f, u) in enumerate(jobs):
        if k % nshard == shard:
            process(f, u)
