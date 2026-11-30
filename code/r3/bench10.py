"""R3 dev benchmark on n=10 coalition-logit tables (exact ground truth). Usage: bench10.py <glob> <out.json>"""
import sys, os, glob, json, zlib, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.set_num_threads(1)
from flv import cv2, estimators as E
from flv.games import exact_shapley

class TabGame:
    def __init__(s, lg, y, w, utility):
        s.L = lg; s.y = y; s.w = w; s.utility = utility; s.n = len(w); s.full = (1 << s.n) - 1
        s.vt = cv2.U(lg, y, utility).double().numpy(); s.cache = set()
        s.z0 = lg[0]; s.Z = lg[[1 << i for i in range(s.n)]]
    def logits(s, m): s.cache.add(m); return s.L[m]
    def v(s, m): s.cache.add(m); return float(s.vt[m])
    @property
    def count(s): return len(s.cache)

R = lambda f, G: cv2.renorm(f, G)
METH = {
 'oa_renorm': lambda G, B, r: cv2.oa_renorm(G), 'oa_prop': lambda G, B, r: cv2.oa_renorm(G, mode="prop"),
 'calm': lambda G, B, r: cv2.calm(G, B, r, select=True, combo=True, design="loo"),
 'calm_fitonly': lambda G, B, r: cv2.calm(G, 2 * G.n + 2, r),
 'calm_noshrink': lambda G, B, r: cv2.calm(G, B, r, select=True, combo=True, shrink=False),
 'calm_nosel': lambda G, B, r: cv2.calm(G, B, r),
 'cv_js': lambda G, B, r: cv2.calm(G, B, r, fit=False),
 'cv_old': lambda G, B, r: cv2.calm(G, B, r, fit=False, shrink=False),
 'cvbeta_r': lambda G, B, r: cv2.cvbeta(G, B, r),
 'mc_r': lambda G, B, r: R(E.mc(G, B, r), G), 'tmc_r': lambda G, B, r: R(E.tmc(G, B, r), G),
 'gtg_r': lambda G, B, r: R(E.gtg(G, B, r), G), 'gtg01_r': lambda G, B, r: R(E.gtg(G, B, r, eps=1e-2), G),
 'kernel': lambda G, B, r: E.kernelshap(G, B, r),
 'owen_r': lambda G, B, r: R(cv2.owen(G, B, r), G), 'regmc': lambda G, B, r: cv2.regmc(G, B, r),
}
BUD = [int(f * 10) for f in (3, 5, 10, 20)]; REPS = int(os.environ.get('REPS', 10))
out = []
for f in sorted(sum([glob.glob(a) for a in sys.argv[1:-1]], [])):
    d = np.load(f); L = torch.as_tensor(d['lg']); y = torch.as_tensor(d['y']); w = d['w']; n = len(w)
    for r_ in range(L.shape[0]):
        for u in ('acc', 'loss'):
            G0 = TabGame(L[r_], y, w, u); phi = exact_shapley(G0.vt, n)
            rec = {'file': os.path.basename(f), 'round': int(d['rounds'][r_]), 'utility': u, 'exact': phi.tolist(), 'est': {}}
            for name, fn in METH.items():
                for B in ([0] if name in ('oa_renorm', 'oa_prop', 'calm_fitonly') else BUD):
                    for rep in range(1 if name in ('oa_renorm', 'oa_prop') else REPS):
                        G = TabGame(L[r_], y, w, u); rng = np.random.default_rng([zlib.crc32(name.encode()), B, rep, r_])
                        tt = time.time(); e = fn(G, B, rng); wall = time.time() - tt   # server-side overhead (table lookups ~0)
                        rec['est'][f'{name}|{B}|{rep}'] = [list(map(float, e)), G.count, wall]
            out.append(rec)
    print(f, time.strftime('%H:%M:%S'), flush=True)
json.dump(out, open(sys.argv[-1], 'w'))
