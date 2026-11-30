"""Predictive check of the curvature surrogate on coalitions NOT used in its fit.
For every n=10 table and round: fit g on the deployable design (n LOO + N, exactly as CALM), then predict the logits and
utilities of every coalition of size 2..n-2 (none of them enters the fit).  Compared predictors:
  oa        : logit averaging (g = 0)
  calm      : the CALM surrogate, eq. (5), g fitted on LOO + N           (deployable, 2n+2 evaluations)
  sc2add    : scalar 2-additive game fitted to the same 2n+2 utilities    (deployable)
  sccurv    : CALM's functional form on scalar utilities (same coalitions) (deployable)
  calm_orac : eq. (5) with g fitted on ALL 2^n coalitions                  (oracle: cost of the restrictive structure)
  full2_orac: unrestricted second-order model (free symmetric H per coordinate) fitted on ALL 2^n coalitions (oracle)
Reports, per size k and pooled over k in {2..n-2} and at k = n/2:
  logit R2 vs OA  = 1 - ||z - zhat||^2 / ||z - z_OA||^2   (fraction of OA's logit error removed),
  mean |v(S) - vhat(S)| for acc and loss.
Usage: predcheck.py <out.json> <glob...>"""
import sys, os, glob, json, itertools, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
torch.set_num_threads(4)
from flv import cv2
import new_estimators as N4
from bench_r4 import TabGame


def design_rows(n, w, masks):
    """a-weights (len(masks), n) for coalition masks."""
    A = np.zeros((len(masks), n))
    for r, m in enumerate(masks):
        idx = cv2.bits_of(m, n); A[r, idx] = w[idx] / w[idx].sum()
    return A


def main():
    out_path = sys.argv[1]; files = sorted(sum([glob.glob(a) for a in sys.argv[2:]], []))
    res = []
    for f in files:
        d = np.load(f); L = torch.as_tensor(d['lg']).double(); y = torch.as_tensor(d['y']); w = np.asarray(d['w'], float); n = len(w)
        full = (1 << n) - 1; allm = list(range(1, full + 1))
        A_all = design_rows(n, w, allm)
        test = [m for m in allm if 2 <= bin(m).count('1') <= n - 2]
        loo = [full ^ (1 << i) for i in range(n)] + [full]
        # design matrices (shared across logit coordinates)
        Xc = lambda A: -0.5 * A * (1 - A)                                     # restricted model: n params
        iu = np.triu_indices(n)
        Xf = lambda A: np.hstack([-0.5 * A, 0.5 * (A[:, :, None] * A[:, None, :])[:, iu[0], iu[1]] * np.where(iu[0] == iu[1], 1.0, 2.0)])
        for r_ in range(L.shape[0]):
            Lr = L[r_]; Z = Lr[[1 << i for i in range(n)]]; m_, K = Lr.shape[1], Lr.shape[2]
            Zf = Z.reshape(n, -1).numpy()
            def oa_of(masks):
                return design_rows(n, w, masks) @ Zf
            Y_all = Lr[allm].reshape(len(allm), -1).numpy(); R_all = Y_all - A_all @ Zf    # residual vs OA
            pos = {m: k for k, m in enumerate(allm)}
            # deployable CALM fit (identical to cv2.fit_curvature on loo + N, ridge 1e-6)
            Xl = Xc(A_all[[pos[m] for m in loo]]); Rl = R_all[[pos[m] for m in loo]]
            g = np.linalg.solve(Xl.T @ Xl + 1e-6 * np.eye(n), Xl.T @ Rl)
            go = np.linalg.lstsq(Xc(A_all), R_all, rcond=None)[0]                         # oracle restricted
            hf = np.linalg.lstsq(Xf(A_all), R_all, rcond=None)[0]                         # oracle unrestricted
            ti = np.array([pos[m] for m in test]); At = A_all[ti]
            preds = {'oa': At @ Zf, 'calm': At @ Zf + Xc(At) @ g, 'calm_orac': At @ Zf + Xc(At) @ go,
                     'full2_orac': At @ Zf + Xf(At) @ hf}
            Yt = Y_all[ti]; base = ((Yt - preds['oa']) ** 2).sum(1)
            sizes = np.array([bin(m).count('1') for m in test])
            rec = {'file': os.path.basename(f), 'round': int(d['rounds'][r_]), 'n': n, 'logitR2': {}, 'abs': {}}
            for nm, P in preds.items():
                err = ((Yt - P) ** 2).sum(1)
                rec['logitR2'][nm] = {'pooled': float(1 - err.sum() / base.sum()), 'mid': float(1 - err[sizes == n // 2].sum() / base[sizes == n // 2].sum()),
                                      'by_k': {int(k): float(1 - err[sizes == k].sum() / base[sizes == k].sum()) for k in range(2, n - 1)}}
            yt = torch.as_tensor(y)
            for u in ('acc', 'loss'):
                G = TabGame(L[r_].float(), yt, w, u); vt = G.vt; vtest = vt[test]
                pu = {nm: cv2.U(torch.as_tensor(P).reshape(len(test), m_, K), yt, u).double().numpy() for nm, P in preds.items()}
                S2 = N4.Scalar2Add(TabGame(L[r_].float(), yt, w, u)); pu['sc2add'] = np.array([S2.value(m) for m in test])
                SC = N4.ScalarCurv(TabGame(L[r_].float(), yt, w, u)); pu['sccurv'] = SC.tab[test]
                spread = float(np.abs(vtest - vtest.mean()).mean())
                rec['abs'][u] = {nm: {'pooled': float(np.abs(vtest - p).mean()), 'mid': float(np.abs(vtest - p)[sizes == n // 2].mean())} for nm, p in pu.items()}
                rec['abs'][u]['_spread'] = spread
            res.append(rec)
        print(f, flush=True)
    json.dump(res, open(out_path, 'w'))


if __name__ == '__main__':
    main()
