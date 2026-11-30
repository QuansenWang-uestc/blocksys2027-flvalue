import sys, os, glob, json, zlib, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.set_num_threads(1)
from flv import cv2
from flv.games import exact_shapley
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bench10.py')).read().split("R = lambda")[0].split("from flv.games import exact_shapley")[1])
METH = {d: (lambda d: lambda G, B, r: cv2.calm(G, B, r, select=True, combo=True, design=d))(d) for d in ("loo", "pairs", "strat", "loo+pairs")}
METH.update({"fitonly_" + d: (lambda d: lambda G, B, r: cv2.calm(G, 0 if False else (2 * G.n + 2 if d != "loo+pairs" else 3 * G.n + 2), r, design=d))(d) for d in ("loo", "pairs", "strat", "loo+pairs")})
METH["oa_renorm"] = lambda G, B, r: cv2.oa_renorm(G)
BUD = [30, 50, 100]; REPS = 4; out = []
for f in sys.argv[1:-1]:
    d = np.load(f); L = torch.as_tensor(d['lg']); y = torch.as_tensor(d['y']); w = d['w']; n = len(w)
    for r_ in range(L.shape[0]):
        for u in ('acc', 'loss'):
            G0 = TabGame(L[r_], y, w, u); phi = exact_shapley(G0.vt, n)
            rec = {'file': os.path.basename(f), 'round': int(d['rounds'][r_]), 'utility': u, 'exact': phi.tolist(), 'est': {}}
            for name, fn in METH.items():
                fixed = name.startswith('fitonly') or name == 'oa_renorm'
                for B in ([0] if fixed else BUD):
                    for rep in range(1 if fixed else REPS):
                        G = TabGame(L[r_], y, w, u); rng = np.random.default_rng([zlib.crc32(b'calm'), B, rep, r_])
                        rec['est'][f'{name}|{B}|{rep}'] = [list(map(float, fn(G, B, rng))), G.count]
            out.append(rec)
json.dump(out, open(sys.argv[-1], 'w'))
