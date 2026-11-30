"""POST-HOC sensitivity of CALM to the ridge lambda of the curvature fit (frozen value 1e-6), held-out n = 10 tables,
B = 5n, both utilities, 3 repetitions with the same seeds for every lambda; plus the conditioning of the fit:
eigenvalues of M^T M (M: rows -1/2 a(1-a) of the n LOO coalitions and N) for the actual weights (n = 10) and for equal
weights at n = 10, 50, 100.  cv2.py is not modified (the default ridge is overridden in this process only).
Usage: lam_r5.py <out.json>"""
import sys, os, glob, json, numpy as np, torch
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
torch.set_num_threads(1)
from flv import cv2
from flv.games import exact_shapley
LAMS = [1e-8, 1e-6, 1e-4, 1e-2]


class TabGame:   # identical to code/r4/bench_r4.py
    def __init__(s, lg, y, w, utility):
        s.L = lg; s.y = y; s.w = w; s.utility = utility; s.n = len(w); s.full = (1 << s.n) - 1
        s.vt = cv2.U(lg, y, utility).double().numpy(); s.cache = set()
        s.z0 = lg[0]; s.Z = lg[[1 << i for i in range(s.n)]]
    def logits(s, m): s.cache.add(m); return s.L[m]
    def v(s, m): s.cache.add(m); return float(s.vt[m])
    @property
    def count(s): return len(s.cache)


def design(w):
    n = len(w); full = (1 << n) - 1; rows = []
    for m in [full ^ (1 << i) for i in range(n)] + [full]:
        idx = cv2.bits_of(m, n); a = np.zeros(n); a[idx] = w[idx] / w[idx].sum(); rows.append(-0.5 * a * (1 - a))
    M = np.array(rows); ev = np.linalg.eigvalsh(M.T @ M)
    return float(ev[0]), float(ev[-1])


def one(f):
    d = np.load(f); y = torch.as_tensor(d["y"]); w = d["w"]; out = {"file": os.path.basename(f), "eig": design(w), "err": {}}
    for ri in range(len(d["rounds"])):
        lg = torch.as_tensor(d["lg"][ri])
        for u in ("acc", "loss"):
            G0 = TabGame(lg, y, w, u); ex = exact_shapley(G0.vt, G0.n); nx = np.linalg.norm(ex)
            for lam in LAMS:
                cv2.fit_curvature.__defaults__ = (lam,)
                for rep in range(3):
                    G = TabGame(lg, y, w, u)
                    est = cv2.calm(G, 5 * G.n, np.random.default_rng(10007 * rep + ri), select=True, combo=True, design="loo")
                    out["err"].setdefault("%s|%g" % (u, lam), []).append(float(np.linalg.norm(est - ex) / nx))
    cv2.fit_curvature.__defaults__ = (1e-6,)
    return out


if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(ROOT, "results", "heldout", "tables", "lgK_*.npz")))
    with Pool(int(os.environ.get("NPROC", "12"))) as p:
        R = p.map(one, files)
    res = {"lams": LAMS, "files": R, "groups": {}}
    for g, sel in (("A", lambda f: "r18m" not in f), ("B", lambda f: "r18m" in f)):
        S = [r for r in R if sel(r["file"])]
        res["groups"][g] = {k: float(np.mean([np.mean(r["err"][k]) for r in S])) for k in S[0]["err"]}
        res["groups"][g]["eig_min_mean"] = float(np.mean([r["eig"][0] for r in S]))
        res["groups"][g]["cond_max"] = float(np.max([r["eig"][1] / r["eig"][0] for r in S]))
    eq = {}
    for n in (10, 50, 100):
        lo, hi = design(np.ones(n)); eq[n] = {"eig_min": lo, "eig_max": hi, "cond": hi / lo, "lam_over_eigmin": 1e-6 / lo}
    res["equal_weights"] = eq
    print(json.dumps(res["groups"], indent=1)); print(json.dumps(eq))
    json.dump(res, open(sys.argv[1], "w"), indent=1)
