import sys, os, glob, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flv.games import exact_shapley, utility_from_logits
def U(lg, y, u): return utility_from_logits(torch.as_tensor(lg, dtype=torch.float32), torch.as_tensor(y), u).double().numpy()
res = {}; rng = np.random.default_rng(0)
for f in sorted(glob.glob(sys.argv[1])):
    d = np.load(f); L = d['lg'].astype(np.float64); y = d['y']; w = d['w']; n = len(w); full = 1 << n
    masks = np.arange(full); bits = ((masks[:, None] >> np.arange(n)) & 1).astype(np.float64)
    A = bits * w; s = A.sum(1, keepdims=True); A = np.where(s > 0, A / np.maximum(s, 1e-12), 0)
    Phi = -0.5 * A * (1 - A)   # basis (2^n, n)
    for r in range(L.shape[0]):
        lg = L[r]; z0 = lg[0]; zi = lg[[1 << i for i in range(n)]]
        oa = np.einsum('cn,nmk->cmk', A, zi); oa[0] = z0
        R = (lg - oa).reshape(full, -1)
        def fit(idx, ridge=1e-6):
            M = Phi[idx]; g = np.linalg.solve(M.T @ M + ridge * np.eye(n), M.T @ R[idx])
            return oa + (Phi @ g).reshape(oa.shape)
        pre = []
        for _ in range(2):
            p = rng.permutation(n); m = 0
            for i in p[:-1]:
                m |= 1 << int(i); pre.append(m)
        pre = sorted(set(pre) - set(1 << i for i in range(n)) - {0})
        loo = [full - 1 - (1 << i) for i in range(n)] + [full - 1]
        cands = {'oa': oa, 'D_oracle': fit(np.arange(full)), 'D_loo': fit(loo), 'D_pre2': fit(pre + [full - 1])}
        for u in ('acc', 'loss'):
            v = U(lg, y, u); phi = exact_shapley(v, n); gain = v[-1] - v[0]; nr = np.linalg.norm(phi)
            for name, sl in cands.items():
                st = U(sl, y, u); st[0] = v[0]; ps = exact_shapley(st, n); psr = ps + (gain - ps.sum()) / n
                res.setdefault((u, name), []).append(np.linalg.norm(psr - phi) / nr)
    print(os.path.basename(f)[:24], ' '.join(f'{k[0]}:{k[1]}={np.mean(v):.3f}' for k, v in res.items()), flush=True)
