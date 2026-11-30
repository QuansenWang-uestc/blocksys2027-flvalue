"""Analyse bench_live JSONs: reference-noise-corrected relative error, per round and cumulative over valued rounds."""
import sys, json, glob, numpy as np, collections
per = collections.defaultdict(list); cum = collections.defaultdict(list); wall = collections.defaultdict(list)
for f in sorted(sum([glob.glob(a) for a in sys.argv[1:]], [])):
    D = json.load(open(f)); n = len(D['kind'])
    acc = collections.defaultdict(lambda: [0, 0, 0])   # (u, name, B, rep) -> [sum est, sum ref, sum refvar]
    for rec in D['rows']:
        ref = np.array(rec['ref']); rv = np.array(rec['ref_var']); u = rec['utility']
        for k, val in rec['est'].items():
            name, B, rep = k.split('|'); e = np.array(val[0]); B = int(B)
            per[(n, u, name, B)].append(max((e - ref) @ (e - ref) - rv.sum(), 0) / max(ref @ ref - rv.sum(), 1e-30))
            a = acc[(u, name, B, rep)]; a[0] = a[0] + e; a[1] = a[1] + ref; a[2] = a[2] + rv
            if val[2] is not None: wall[(n, u, name, B)].append((val[2], val[3] or 0.0, val[1]))
    for (u, name, B, rep), (E, R, V) in acc.items():
        cum[(n, u, name, B)].append(max((E - R) @ (E - R) - V.sum(), 0) / max(R @ R - V.sum(), 1e-30))
ns = sorted(set(k[0] for k in per))
for n in ns:
    for u in ('acc', 'loss'):
        print(f'== n={n} {u}  sqrt(mean rel MSE): per-round | cumulative')
        names = sorted(set(k[2] for k in per if k[0] == n and k[1] == u))
        for name in names:
            Bs = sorted(set(k[3] for k in per if k[0] == n and k[1] == u and k[2] == name))
            print('%-14s' % name, ' '.join('%4dn:%.3f|%.3f' % (B // n if B else 0, np.sqrt(np.mean(per[(n, u, name, B)])), np.sqrt(np.mean(cum[(n, u, name, B)]))) for B in Bs))
