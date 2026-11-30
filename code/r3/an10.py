import sys, json, numpy as np, collections
D = json.load(open(sys.argv[1])); per = collections.defaultdict(list); cum = collections.defaultdict(lambda: collections.defaultdict(list))
for rec in D:
    ex = np.array(rec['exact']); key0 = (rec['file'], rec['utility'])
    for k, val in rec['est'].items():
        e, cnt = val[0], val[1]
        name, B, rep = k.split('|'); e = np.array(e)
        per[(rec['utility'], name, int(B))].append(np.linalg.norm(e - ex) / np.linalg.norm(ex))
        cum[(rec['utility'], name, int(B), rep)][rec['file']].append((e, ex))
cerr = collections.defaultdict(list)
for (u, name, B, rep), byf in cum.items():
    for f, lst in byf.items():
        E = sum(a for a, b in lst); X = sum(b for a, b in lst); cerr[(u, name, B)].append(np.linalg.norm(E - X) / np.linalg.norm(X))
names = sorted(set(k[1] for k in per)); 
for u in ('acc', 'loss'):
    print('==', u, '(per-round | cumulative)')
    for name in names:
        Bs = sorted(set(k[2] for k in per if k[0] == u and k[1] == name))
        print('%-14s' % name, ' '.join('B%d:%.3f|%.3f' % (B, np.mean(per[(u, name, B)]), np.mean(cerr[(u, name, B)])) for B in Bs))
