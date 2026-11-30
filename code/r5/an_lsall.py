"""Analysis of bench_lsall.py outputs: per-round relative error (mean over rounds and reps, then federations) of CALM and
of the all-coalition least-squares fit (calm_lsall), ratio lsall/CALM with federation bootstrap 95% CI and win counts.
Usage: an_lsall.py <out.json> <group>=<glob>[!<exclude substring>] [...]"""
import sys, json, glob, numpy as np


def fed_err(path, name, B, u):
    d = json.load(open(path)); e = []
    for r in d:
        if r['utility'] != u:
            continue
        ph = np.array(r['exact']); nrm = np.linalg.norm(ph)
        ks = [k for k in r['est'] if k.startswith(f'{name}|{B}|')]
        e.append(np.mean([np.linalg.norm(np.array(r['est'][k][0]) - ph) / nrm for k in ks]))
    return float(np.mean(e))


def main():
    out = {}; rng = np.random.default_rng(0); groups = {}
    for a in sys.argv[2:]:
        g, pat = a.split('=', 1); pat, _, excl = pat.partition('!')     # 'A=glob!substr' drops files containing substr
        groups.setdefault(g, []).extend(f for f in sorted(glob.glob(pat)) if not (excl and excl in f))
    for g, files in groups.items():
        files = sorted(set(files)); res = {'n_fed': len(files)}
        for u in ('acc', 'loss'):
            for B in (30, 50, 100, 200):
                c = np.array([fed_err(f, 'calm', B, u) for f in files]); l = np.array([fed_err(f, 'calm_lsall', B, u) for f in files])
                bs = [l[i].mean() / c[i].mean() for i in (rng.integers(0, len(files), len(files)) for _ in range(10000))]
                res[f'{u}|{B}'] = {'calm': c.mean(), 'lsall': l.mean(), 'ratio_ls_over_calm': l.mean() / c.mean(),
                                   'ci95': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                   'calm_wins': int((c < l).sum())}
                print(g, u, B, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[f'{u}|{B}'].items()})
        out[g] = res
    json.dump(out, open(sys.argv[1], 'w'), indent=1)


if __name__ == "__main__":
    main()
