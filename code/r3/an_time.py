"""Time-matched comparison from bench_live JSONs: for each method and budget, total time = server overhead (wall minus
model-evaluation time, measured in rep 0) + count * t_eval, with t_eval = the measured cost of one coalition evaluation
for the model at hand (argument, seconds). Prints error vs time for each method (cumulative relative error)."""
import sys, json, glob, numpy as np, collections
t_eval = float(sys.argv[1]); files = sum([glob.glob(a) for a in sys.argv[2:]], [])
over = collections.defaultdict(list); cnt = collections.defaultdict(list); cum = collections.defaultdict(list)
for f in files:
    D = json.load(open(f)); n = len(D['kind']); acc = collections.defaultdict(lambda: [0, 0, 0])
    for rec in D['rows']:
        ref = np.array(rec['ref']); rv = np.array(rec['ref_var']); u = rec['utility']
        for k, val in rec['est'].items():
            name, B, rep = k.split('|'); B = int(B); e = np.array(val[0])
            a = acc[(u, name, B, rep)]; a[0] = a[0] + e; a[1] = a[1] + ref; a[2] = a[2] + rv
            cnt[(n, u, name, B)].append(val[1])
            if val[2] is not None: over[(n, u, name, B)].append(val[2] - val[3])
    for (u, name, B, rep), (E, R, V) in acc.items():
        cum[(n, u, name, B)].append(max((E - R) @ (E - R) - V.sum(), 0) / max(R @ R - V.sum(), 1e-30))
for key in sorted(cum):
    n, u, name, B = key
    T = np.mean(over[key]) + np.mean(cnt[key]) * t_eval
    print(f'n={n} {u:4s} {name:14s} B={B:5d} evals={np.mean(cnt[key]):7.1f} overhead={np.mean(over[key]):6.2f}s time={T:7.2f}s err={np.sqrt(np.mean(cum[key])):.3f}')
