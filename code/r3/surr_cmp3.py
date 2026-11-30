import sys, os, glob, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flv.games import exact_shapley, utility_from_logits
def U(lg, y, u): return utility_from_logits(torch.as_tensor(lg, dtype=torch.float32), torch.as_tensor(y), u).double().numpy()
res = {}; rng = np.random.default_rng(0)
for f in sorted(glob.glob(sys.argv[1])):
    d = np.load(f); L = d['lg'].astype(np.float64); y = d['y']; w = d['w']; n = len(w); full = 1 << n
    masks = np.arange(full); bits = ((masks[:, None] >> np.arange(n)) & 1).astype(np.float64)
    A = bits * w; s = A.sum(1, keepdims=True); A = np.where(s > 0, A / np.maximum(s, 1e-12), 0)
    PD = -0.5 * A * (1 - A)
    for r in range(L.shape[0]):
        K = d['K'][r]; K = K / np.mean(np.diag(K))
        PK = 0.5 * (np.einsum('ci,ij,cj->c', A, K, A) - A @ np.diag(K))[:, None]
        lg = L[r]; z0 = lg[0]; zi = lg[[1 << i for i in range(n)]]
        oa = np.einsum('cn,nmk->cmk', A, zi); oa[0] = z0
        R = (lg - oa).reshape(full, -1)
        def fit(P, idx, ridge=1e-6):
            M = P[idx]; g = np.linalg.solve(M.T @ M + ridge * np.eye(M.shape[1]), M.T @ R[idx])
            return oa + (P @ g).reshape(oa.shape)
        loo = [full - 1 - (1 << i) for i in range(n)] + [full - 1]
        pre = []
        for _ in range(2):
            p = rng.permutation(n); m = 0
            for i in p[:-1]:
                m |= 1 << int(i); pre.append(m)
        pre = sorted(set(pre) - set(1 << i for i in range(n)) - {0}) + [full - 1]
        PDK = np.hstack([PD, PK])
        cands = {'oa': oa, 'K_N': fit(PK, [full - 1]), 'D_loo': fit(PD, loo), 'DK_loo': fit(PDK, loo), 'DK_pre2': fit(PDK, pre),
                 'DK_oracle': fit(PDK, np.arange(full))}
        for u in ('acc', 'loss'):
            v = U(lg, y, u); phi = exact_shapley(v, n); gain = v[-1] - v[0]; nr = np.linalg.norm(phi)
            for name, sl in cands.items():
                st = U(sl, y, u); st[0] = v[0]; ps = exact_shapley(st, n); psr = ps + (gain - ps.sum()) / n
                res.setdefault((u, name), []).append(np.linalg.norm(psr - phi) / nr)
        for name, sl in cands.items():
            res.setdefault(('logitR2', name), []).append(1 - ((lg - sl) ** 2).sum() / ((lg - oa) ** 2).sum())
    print(os.path.basename(f)[:26], ' '.join(f'{k[0]}:{k[1]}={np.mean(v):.3f}' for k, v in res.items()), flush=True); res = {}
