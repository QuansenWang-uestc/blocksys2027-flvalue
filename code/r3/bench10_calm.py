import sys, os, glob, json, zlib, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.set_num_threads(1)
from flv import cv2
from flv.games import exact_shapley
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bench10.py')).read().split("R = lambda")[0].split("from flv.games import exact_shapley")[1])
METH = {'calm': lambda G, B, r: cv2.calm(G, B, r), 'calm_combo': lambda G, B, r: cv2.calm(G, B, r, combo=True),
        'calm_sel': lambda G, B, r: cv2.calm(G, B, r, select=True), 'calm_selcombo': lambda G, B, r: cv2.calm(G, B, r, select=True, combo=True),
        'cv_js': lambda G, B, r: cv2.calm(G, B, r, fit=False)}
BUD = [30, 40, 80, 160]; REPS = 4; out = []
for f in sys.argv[1:-1]:
    d = np.load(f); L = torch.as_tensor(d['lg']); y = torch.as_tensor(d['y']); w = d['w']; n = len(w)
    for r_ in range(L.shape[0]):
        for u in ('acc', 'loss'):
            G0 = TabGame(L[r_], y, w, u); phi = exact_shapley(G0.vt, n)
            rec = {'file': os.path.basename(f), 'round': int(d['rounds'][r_]), 'utility': u, 'exact': phi.tolist(), 'est': {}}
            for name, fn in METH.items():
                for B in BUD:
                    for rep in range(REPS):
                        G = TabGame(L[r_], y, w, u); rng = np.random.default_rng([zlib.crc32(name.encode()) if not name.startswith('calm') else zlib.crc32(b'calm'), B, rep, r_])
                        rec['est'][f'{name}|{B}|{rep}'] = [list(map(float, fn(G, B, rng))), G.count]
            out.append(rec)
json.dump(out, open(sys.argv[-1], 'w'))
