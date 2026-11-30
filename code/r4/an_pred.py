"""Summarise predcheck JSON: mean over rounds (and tables) of logit R2 vs OA and of |v - vhat| on unseen coalitions.
Usage: an_pred.py <predcheck.json> [filter-substring ...]"""
import sys, json, numpy as np
D = json.load(open(sys.argv[1])); flt = sys.argv[2:]
out = {}
for name, keep in [('all', lambda f: True)] + [(s, (lambda s: (lambda f: s[3:] not in f) if s.startswith('not') else (lambda f: s in f))(s)) for s in flt]:
    R = [r for r in D if keep(r['file'])]
    if not R: continue
    o = {'n_rounds': len(R)}
    for nm in R[0]['logitR2']:
        o[f'R2_{nm}_pooled'] = float(np.mean([r['logitR2'][nm]['pooled'] for r in R]))
        o[f'R2_{nm}_mid'] = float(np.mean([r['logitR2'][nm]['mid'] for r in R]))
    for u in ('acc', 'loss'):
        for nm in R[0]['abs'][u]:
            if nm == '_spread': o[f'abs_{u}_spread'] = float(np.mean([r['abs'][u]['_spread'] for r in R])); continue
            o[f'abs_{u}_{nm}_mid'] = float(np.mean([r['abs'][u][nm]['mid'] for r in R]))
            o[f'abs_{u}_{nm}_pooled'] = float(np.mean([r['abs'][u][nm]['pooled'] for r in R]))
    out[name] = o
    print(name, {k: round(v, 4) for k, v in o.items()})
if len(sys.argv) > 1: json.dump(out, open(sys.argv[1].replace('.json', '_summary.json'), 'w'), indent=1)
