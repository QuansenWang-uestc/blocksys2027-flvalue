"""POST-HOC same-information baseline (round 5): CALM's curvature model fitted by least squares to ALL coalitions that
CALM evaluates within the budget (the leave-one-out coalitions plus every prefix of CALM's residual permutations, same RNG
stream as 'calm' in code/r4/bench_r4.py, hence exactly the same coalitions), without residual sampling: the renormalized
surrogate SV is returned. Also re-runs 'calm' and 'calm_fitonly' for a paired comparison.
Usage: bench_lsall.py <glob...> <out.json>   (n = 10 tables; exact ground truth)"""
import sys, os, glob, json, zlib, time, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'r4'))
torch.set_num_threads(1)
from flv import cv2
from flv.games import exact_shapley
from bench_r4 import TabGame


def lsall(G, B, rng):
    n, full = G.n, G.full
    G.v(0); G.v(full)
    for i in range(n):
        G.v(1 << i)
    loo = [full ^ (1 << i) for i in range(n)]
    for m in loo:
        G.v(m)
    fit = list(loo)
    while True:                                    # same permutation stream and stopping rule as cv2.calm
        p = rng.permutation(n); pref = cv2._perm_prefixes(p)
        if G.count + sum(1 for m in pref if m not in G.cache) > B:
            break
        for m in pref:
            G.v(m)
            if bin(m).count('1') >= 2 and m not in fit:
                fit.append(m)
    g = cv2.fit_curvature(G, fit + ([full] if full not in fit else []))
    S = cv2.Surrogate(G.z0, G.Z, G.w, G.y, G.utility, g)
    phi = S.shapley_exact(); gain = G.v(full) - G.v(0)
    return phi + (gain - phi.sum()) / n, len(fit)


METH = {'calm_lsall': lsall,
        'calm': lambda G, B, r: (cv2.calm(G, B, r, select=True, combo=True, design="loo"), None)}
BUD = [int(f * 10) for f in (3, 5, 10, 20)]; REPS = int(os.environ.get('REPS', 10))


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
                    for B in BUD:
                        for rep in range(REPS):
                            G = TabGame(L[r_], y, w, u)
                            rng = np.random.default_rng([zlib.crc32(b'calm'), B, rep, r_])   # CALM's stream for both
                            e, nf = fn(G, B, rng)
                            assert G.count <= B
                            rec['est'][f'{name}|{B}|{rep}'] = [list(map(float, e)), G.count, nf]
                out.append(rec)
        print(f, time.strftime('%H:%M:%S'), flush=True)
    json.dump(out, open(sys.argv[-1], 'w'))


if __name__ == "__main__":
    main()
