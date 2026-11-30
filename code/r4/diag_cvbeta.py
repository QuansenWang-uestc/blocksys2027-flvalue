"""Diagnose CV-beta (cv2.cvbeta, frozen) on n=10 tables: number of permutations T, fitted beta range, error.
Usage: diag_cvbeta.py <glob> <out.json> -> prints per budget: mean T, share of |beta|>3, mean/median/max error (orig vs regularised)."""
import sys, os, glob, zlib, numpy as np, torch, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from flv import cv2; from flv.games import exact_shapley
import new_estimators as N4
from bench_r4 import TabGame
S = collections.defaultdict(list)
for f in sorted(glob.glob(sys.argv[1])):
    d = np.load(f); L = torch.as_tensor(d['lg']); y = torch.as_tensor(d['y']); w = d['w']; n = len(w)
    for r_ in range(L.shape[0]):
        for u in ('acc',):
            ex = exact_shapley(TabGame(L[r_], y, w, u).vt, n)
            for B in (30, 50, 100, 200):
                for rep in range(10):
                    G = TabGame(L[r_], y, w, u); rng = np.random.default_rng([zlib.crc32(b'cvbeta_r'), B, rep, r_])
                    e = cv2.cvbeta(G, B, rng)
                    # T = number of complete permutations that fitted in the budget (recount)
                    G2 = TabGame(L[r_], y, w, u); rng2 = np.random.default_rng([zlib.crc32(b'cvbeta_r'), B, rep, r_])
                    G2.v(0); G2.v(G2.full); [G2.v(1 << i) for i in range(n)]; T = 0
                    while True:
                        p = rng2.permutation(n); pref = cv2._perm_prefixes(p)
                        if G2.count + sum(1 for m in pref if m not in G2.cache) > B: break
                        [G2.v(m) for m in pref]; T += 1
                    G3 = TabGame(L[r_], y, w, u); e3 = N4.cvbeta_reg(G3, B, np.random.default_rng([zlib.crc32(b'cvbeta_r'), B, rep, r_]))
                    nx = np.linalg.norm(ex)
                    S[B].append((T, np.linalg.norm(e - ex) / nx, np.linalg.norm(e3 - ex) / nx))
for B, v in S.items():
    a = np.array(v)
    print(f"B={B}: mean T={a[:,0].mean():.1f} (min {a[:,0].min():.0f}); err orig mean {a[:,1].mean():.3f} median {np.median(a[:,1]):.3f} max {a[:,1].max():.1f}; "
          f"err reg mean {a[:,2].mean():.3f} max {a[:,2].max():.2f}; orig err mean when T<=2: {a[a[:,0]<=2,1].mean() if (a[:,0]<=2).any() else float('nan'):.2f}")

import json
json.dump({str(B): {"T_mean": float(np.array(v)[:, 0].mean()), "T_min": float(np.array(v)[:, 0].min()), "orig_mean": float(np.array(v)[:, 1].mean()),
                    "orig_median": float(np.median(np.array(v)[:, 1])), "orig_max": float(np.array(v)[:, 1].max()), "reg_mean": float(np.array(v)[:, 2].mean()),
                    "reg_max": float(np.array(v)[:, 2].max())} for B, v in S.items()}, open(sys.argv[2], "w"), indent=1)
