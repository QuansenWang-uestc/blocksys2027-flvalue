"""Compare surrogate games on full coalition-logit tables (n=10): exact SV of v vs exact SV of each surrogate."""
import sys, os, glob, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flv.games import exact_shapley, utility_from_logits
def U(lg, y, u): return utility_from_logits(torch.as_tensor(lg), torch.as_tensor(y), u).double().numpy()
res = {}
for f in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else '../results/r3dev/lg_*.npz')):
    d = np.load(f); L = d['lg']; y = d['y']; w = d['w']; n = len(w); full = 1 << n
    masks = np.arange(full); bits = ((masks[:, None] >> np.arange(n)) & 1).astype(np.float64)
    A = bits * w; s = A.sum(1, keepdims=True); A = np.where(s > 0, A / np.maximum(s, 1e-12), 0)
    k2 = 1 - (A ** 2).sum(1); k2[0] = 0; kap = k2 / k2[-1]
    for r in range(L.shape[0]):
        lg = L[r]; z0 = lg[0]; zi = lg[[1 << i for i in range(n)]]
        oa = np.einsum('cn,nmk->cmk', A, zi); oa[0] = z0
        gap = lg[-1] - oa[-1]
        jc = oa + kap[:, None, None] * gap[None]
        for u in ('acc', 'loss'):
            v = U(lg, y, u); phi = exact_shapley(v, n); gain = v[-1] - v[0]; nr = np.linalg.norm(phi)
            for name, sl in (('oa', oa), ('jc', jc)):
                st = U(sl, y, u); ps = exact_shapley(st, n); psr = ps + (gain - ps.sum()) / n
                res.setdefault((u, name), []).append(np.linalg.norm(psr - phi) / nr)
                res.setdefault((u, name + '_resvar'), []).append(np.var(np.diff(v - st)))  # crude
    print(os.path.basename(f), {k: round(float(np.mean(v)), 3) for k, v in res.items() if 'resvar' not in k}, flush=True)
