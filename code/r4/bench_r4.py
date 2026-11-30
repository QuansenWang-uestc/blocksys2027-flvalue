"""Post-hoc benchmark of the additional estimators on n=10 coalition-logit tables (exact ground truth).
Same games, budgets, repetitions and RNG convention as code/r3/bench10.py.  Usage: bench_r4.py <glob...> <out.json>"""
import sys, os, glob, json, zlib, time, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
torch.set_num_threads(1)
from flv import cv2
from flv.games import exact_shapley
import new_estimators as N4

class TabGame:   # identical to code/r3/bench10.py
    def __init__(s, lg, y, w, utility):
        s.L = lg; s.y = y; s.w = w; s.utility = utility; s.n = len(w); s.full = (1 << s.n) - 1
        s.vt = cv2.U(lg, y, utility).double().numpy(); s.cache = set()
        s.z0 = lg[0]; s.Z = lg[[1 << i for i in range(s.n)]]
    def logits(s, m): s.cache.add(m); return s.L[m]
    def v(s, m): s.cache.add(m); return float(s.vt[m])
    @property
    def count(s): return len(s.cache)

METH = {
 'sl': lambda G, B, r: N4.sl(G),
 'sl_res': N4.sl_res, 'sl_calm': N4.sl_calm,
 'ssvarm': N4.ssvarm, 'levshap': N4.levshap, 'ipss': N4.ipss, 'cvbeta_reg': N4.cvbeta_reg,
 'loo_r': lambda G, B, r: N4.loo_r(G), 'ks_same': lambda G, B, r: N4.ks_same(G), 'ua_r': lambda G, B, r: N4.ua_r(G),
 'sc_curv': lambda G, B, r: N4.sc_curv(G), 'sc_curv_res': N4.sc_curv_res, 'sc_curv_calm': N4.sc_curv_calm,
 'calm': lambda G, B, r: cv2.calm(G, B, r, select=True, combo=True, design="loo"),
 'calm_fitonly': lambda G, B, r: cv2.calm(G, 2 * G.n + 2, r),
 # settlement variant: surrogate SV from Ts = 2000 seeded permutations instead of exact enumeration (what CalmLedger checks)
 'calm_mcsur': lambda G, B, r: cv2.calm(G, B, r, select=True, combo=True, design="loo", exact_sur=False, Ts=2000),
 'oa_renorm': lambda G, B, r: cv2.oa_renorm(G),
}
DET = ('sl', 'calm_fitonly', 'oa_renorm', 'loo_r', 'ks_same', 'ua_r', 'sc_curv')
BUD = [int(f * 10) for f in (3, 5, 10, 20)]; REPS = int(os.environ.get('REPS', 10))
ONLY = os.environ.get('ONLY')
if ONLY: METH = {k: v for k, v in METH.items() if k in ONLY.split(',')}
def main():
    if os.path.exists(sys.argv[-1]) and not os.environ.get('FORCE'):
        print('exists, skip', sys.argv[-1]); return
    out = []
    for f in sorted(sum([glob.glob(a) for a in sys.argv[1:-1]], [])):
        d = np.load(f); L = torch.as_tensor(d['lg']); y = torch.as_tensor(d['y']); w = d['w']; n = len(w)
        for r_ in range(L.shape[0]):
            for u in ('acc', 'loss'):
                G0 = TabGame(L[r_], y, w, u); phi = exact_shapley(G0.vt, n)
                rec = {'file': os.path.basename(f), 'round': int(d['rounds'][r_]), 'utility': u, 'exact': phi.tolist(), 'est': {}}
                for name, fn in METH.items():
                    for B in ([0] if name in DET else BUD):
                        for rep in range(1 if name in DET else REPS):
                            G = TabGame(L[r_], y, w, u); rng = np.random.default_rng([zlib.crc32(name.encode()), B, rep, r_])
                            tt = time.time(); e = fn(G, B, rng); wall = time.time() - tt
                            assert B == 0 or G.count <= B, (name, B, G.count)
                            rec['est'][f'{name}|{B}|{rep}'] = [list(map(float, e)), G.count, wall]
                out.append(rec)
        print(f, time.strftime('%H:%M:%S'), flush=True)
    json.dump(out, open(sys.argv[-1], 'w'))


if __name__ == "__main__":
    main()
