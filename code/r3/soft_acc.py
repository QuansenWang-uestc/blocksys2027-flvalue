import sys, os, glob, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flv.games import exact_shapley
from scipy.stats import norm
def hard(lg, y): return (lg.argmax(-1) == y).mean(-1)
def soft(lg, y, tau):
    zy = np.take_along_axis(lg, np.broadcast_to(y[None, :, None], lg.shape[:-1] + (1,)), -1)[..., 0]
    o = lg.copy(); np.put_along_axis(o, np.broadcast_to(y[None, :, None], lg.shape[:-1] + (1,)), -np.inf, -1)
    return norm.cdf((zy - o.max(-1)) / tau).mean(-1)
res = {}
for f in sorted(glob.glob(sys.argv[1])):
    d = np.load(f); L = d['lg'].astype(np.float64); y = d['y']; w = d['w']; n = len(w); full = 1 << n
    masks = np.arange(full); bits = ((masks[:, None] >> np.arange(n)) & 1).astype(np.float64)
    A = bits * w; s = A.sum(1, keepdims=True); A = np.where(s > 0, A / np.maximum(s, 1e-12), 0); PD = -0.5 * A * (1 - A)
    for r in range(L.shape[0]):
        lg = L[r]; zi = lg[[1 << i for i in range(n)]]; oa = np.einsum('cn,nmk->cmk', A, zi); oa[0] = lg[0]
        R = (lg - oa).reshape(full, -1); loo = [full - 1 - (1 << i) for i in range(n)] + [full - 1]
        M = PD[loo]; g = np.linalg.solve(M.T @ M + 1e-6 * np.eye(n), M.T @ R[loo]); dl = oa + (PD @ g).reshape(oa.shape)
        v = hard(lg, y); phi = exact_shapley(v, n); gain = v[-1] - v[0]; nr = np.linalg.norm(phi)
        for sname, sl in (('oa', oa), ('dloo', dl)):
            for tau in (0, 0.1, 0.3, 0.6, 1.0):
                st = hard(sl, y) if tau == 0 else soft(sl, y, tau); st[0] = v[0]
                ps = exact_shapley(st, n); ps = ps + (gain - ps.sum()) / n
                res.setdefault((sname, tau), []).append(np.linalg.norm(ps - phi) / nr)
print(' '.join(f'{k[0]}/t{k[1]}={np.mean(v):.3f}' for k, v in res.items()))
