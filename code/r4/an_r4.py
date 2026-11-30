"""Analysis of the post-hoc comparisons. Same error metrics, federation-level paired bootstrap (10,000 resamples,
seed 0) and strongest-baseline rule as code/r3/an_confirm.py, applied to the estimators added after the confirmation.
On held-out tables these comparisons are POST-HOC (run after the confirmation; not part of the pre-specification).
Usage: an_r4.py <out.json> <group>=<glob> [...]"""
import sys, os, json, glob, collections, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'r3'))
from an_confirm import fed_errors

NEW = ['sl', 'loo_r', 'ks_same', 'ua_r', 'sc_curv', 'sl_res', 'sl_calm', 'sc_curv_res', 'sc_curv_calm', 'ssvarm', 'levshap', 'ipss', 'cvbeta_reg']
FIXED = {'sl', 'loo_r', 'ks_same', 'ua_r', 'sc_curv', 'oa_renorm', 'calm_fitonly'}
SAME_EVAL = ['sl', 'ks_same', 'loo_r', 'ua_r', 'sc_curv']           # use only (a subset of) CALM's 2n+2 coalitions
SAMPLERS = ['sl_res', 'sl_calm', 'sc_curv_res', 'sc_curv_calm', 'ssvarm', 'levshap', 'ipss', 'cvbeta_reg']


def boot(a, b, rng):
    nf = len(a); r = a.mean() / b.mean(); bs = []
    for _ in range(10000):
        ix = rng.integers(0, nf, nf); bs.append(a[ix].mean() / b[ix].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {'ratio': float(r), 'ci95': [float(lo), float(hi)], 'wins': int(np.sum(a < b)), 'n': nf}


def main():
    outp = sys.argv[1]; groups = {}
    for a in sys.argv[2:]:
        g, pat = a.split('=', 1); groups.setdefault(g, []).extend(sorted(glob.glob(pat)))
    rng = np.random.default_rng(0); res = {'groups': {}}
    for g, files in groups.items():
        if not files:
            continue
        feds = [fed_errors(f) for f in files]
        cum = collections.defaultdict(list); pr = collections.defaultdict(list)
        keys = set().union(*[set(o.keys()) for _, o, _ in feds])
        for key in keys:
            for _, o, p in feds:
                cum[key].append(float(np.mean(o[key])) if key in o else np.nan)
                pr[key].append(float(np.mean(p[key])) if key in p else np.nan)
        G = {'files': [os.path.basename(f) for f in files], 'n_feds': len(files), 'table': {}, 'h2h': {}}
        for (u, name, bf), v in cum.items():
            G['table'][f'{u}|{name}|{bf}'] = {'cum_mean': float(np.nanmean(v)), 'per_round_mean': float(np.nanmean(pr[(u, name, bf)]))}
        bfs = sorted(set(k[2] for k in cum if k[1] == 'calm'))
        for metric, src in (('per_round', pr), ('cumulative', cum)):
            for u in ('acc', 'loss'):
                # same-evaluation comparison: CALM's fit alone vs scalar estimators on the same coalitions (budget-free)
                fo = np.array(src[(u, 'calm_fitonly', 0)])
                for b in SAME_EVAL + ['oa_renorm']:
                    if (u, b, 0) in src:
                        G['h2h'][f'{metric}|{u}|fitonly_vs_{b}'] = boot(fo, np.array(src[(u, b, 0)]), rng)
                for bf in bfs:
                    ours = np.array(src[(u, 'calm', bf)])
                    for b in SAME_EVAL + SAMPLERS + ['oa_renorm', 'calm_mcsur']:
                        key = (u, b, 0 if b in FIXED else bf)
                        if key in src:
                            G['h2h'][f'{metric}|{u}|{bf}|calm_vs_{b}'] = boot(ours, np.array(src[key]), rng)
                    new_s = {b: np.mean(src[(u, b, 0 if b in FIXED else bf)]) for b in SAMPLERS if (u, b, 0 if b in FIXED else bf) in src}
                    best = min(new_s, key=new_s.get)
                    G['h2h'][f'{metric}|{u}|{bf}|best_new'] = best
                    print(f'[{g}] {metric:10s} {u:4s} B={bf:2d}n CALM={ours.mean():.3f} best_new={best}={new_s[best]:.3f} '
                          f'ratio={ours.mean() / new_s[best]:.3f} | ' + ' '.join(f'{b}={v:.3f}' for b, v in sorted(new_s.items(), key=lambda t: t[1])[:6]), flush=True)
        res['groups'][g] = G
    json.dump(res, open(outp, 'w'), indent=1)


if __name__ == '__main__':
    main()
