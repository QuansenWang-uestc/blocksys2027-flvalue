"""Additional estimators for the post-hoc comparisons (code/flv/cv2.py stays frozen; nothing here changes CALM).

All estimators take a game G with G.n, G.full, G.v(mask) (counted, cached; G.count = distinct coalitions) and,
where noted, the logit-oracle fields of cv2 (G.z0, G.Z, G.w, G.y, G.utility). Budget B counts distinct coalitions.

  sl        : same-evaluations 2-additive estimator  phi_i = 1/2[(v(i)-v(0)) + (v(N)-v(N\\i))], additively renormalised.
              It is the Shapley value of the 2-additive game (pairwise weights b_il = c_i + c_l) fitted to the 2n+2
              coalitions {0, N, singletons, LOO} -> exact for every such game.  Cost 2n+2 evaluations.
  sl_res    : residual-sampling analogue of CALM with the scalar 2-additive surrogate in place of the logit
              surrogate: permutation sampling of v - s_2add, budget-balanced positive-part JS shrinkage toward
              renormalised SL.  Uses scalar utilities only.
  sl_calm   : identical pipeline to CALM (OA control variate + data-chosen target on [OA, surrogate] + JS),
              with the scalar 2-additive surrogate replacing the logit-curvature surrogate.
  ssvarm    : Stratified SVARM (Kolpaczki et al., AAAI 2024): exact strata from sizes 0,1,n-1,n; sizes 2..n-2
              sampled with the paper's distribution; every sampled coalition updates one stratum of every client.
  levshap   : Leverage SHAP (Musco & Witter, ICLR 2025): coalition sizes uniform (leverage scores), paired
              sampling, importance-weighted efficiency-constrained least squares.
  ipss      : IPSS (Wei et al., ICDE 2025, Alg. 3): all coalitions up to size k*, balanced sample of size k*+1,
              MC-SV aggregation over the evaluated strata; we average the sampled stratum (mean over the sampled
              coalitions containing i), which is the unbiased reading of line 16.
  cvbeta_reg: CV-beta with a shrunk coefficient: beta_i = (cov_i + lam*1)/(var_i + lam) with lam = mean var
              over clients (ridge toward the plain CV coefficient 1), clipped to [0, 2].
"""
import math, numpy as np, torch
from flv import cv2


def renorm(est, G):
    return est + (G.v(G.full) - G.v(0) - est.sum()) / G.n


def _base(G):
    n, full = G.n, G.full
    v0 = G.v(0); vN = G.v(full)
    a = np.array([G.v(1 << i) for i in range(n)]) - v0
    loo = np.array([G.v(full ^ (1 << i)) for i in range(n)]) - v0
    return v0, vN - v0, a, loo


class Scalar2Add:
    """2-additive game with b_il = c_i + c_l fitted to {0, N, singletons, LOO}: s(S) = sum_S a + (|S|-1) sum_S c."""

    def __init__(s, G):
        s.n = G.n; s.u0, s.gN, s.a, loo = _base(G)
        D = s.gN - loo - s.a
        C = D.sum() / (2 * s.n - 2); s.c = (D - C) / (s.n - 2)
        s.phi = s.a + 0.5 * D                       # exact Shapley value of the surrogate (relative to u0)
        s.gain = s.phi.sum()                        # = s(N) - s(0)

    def value(s, m):
        idx = cv2.bits_of(m, s.n)
        if not idx:
            return s.u0
        return s.u0 + s.a[idx].sum() + (len(idx) - 1) * s.c[idx].sum()

    def prefix(s, perm):
        ca = np.cumsum(s.a[perm]); cc = np.cumsum(s.c[perm]); k = np.arange(len(perm))
        return s.u0 + ca + k * cc


def sl(G, B=None, rng=None):
    return renorm(Scalar2Add(G).phi, G)


def _residual_pipeline(G, B, rng, S, use_oa, select, combo, shrink=True):
    """Same steps as cv2.calm after the surrogate is built (residual permutations, combo, target choice, JS)."""
    n, full = G.n, G.full
    gain = G.v(full) - G.v(0)
    phi_s_bal = S.phi - S.phi.mean() + S.gain / n
    rbar = (gain - S.gain) / n
    S0 = cv2.Surrogate(G.z0, G.Z, G.w, G.y, G.utility) if use_oa else None
    margs, margs0 = [], []
    while True:
        p = rng.permutation(n); pref = cv2._perm_prefixes(p)
        if G.count + sum(1 for m in pref if m not in G.cache) > B:
            break
        sv = S.prefix(p)
        sv0 = S0.prefix_values(torch.as_tensor(p[None], device=G.Z.device))[0].double().cpu().numpy() if S0 is not None else None
        prev = G.v(0) - S.u0; prev0 = prev; mg = np.zeros(n); mg0 = np.zeros(n)
        for k, (i, m) in enumerate(zip(p, pref)):
            vm = G.v(m); r = vm - sv[k]; mg[i] = r - prev; prev = r
            if S0 is not None:
                r0 = vm - sv0[k]; mg0[i] = r0 - prev0; prev0 = r0
        margs.append(mg); margs0.append(mg0)
    T = len(margs)
    tgt = phi_s_bal + rbar
    if T == 0:
        return tgt
    Mg = np.array(margs)
    if S0 is not None:
        phi0 = S0.shapley_exact() if n <= 12 else S0.shapley_mc(2000, rng)[0]
        g0 = S0.value(full) - S0.u0; phi0_bal = phi0 - phi0.mean() + g0 / n; Mg0 = np.array(margs0)
        if combo and T >= 2:
            A_ = phi_s_bal[None] + Mg; B_ = phi0_bal[None] + Mg0
            Vf = A_.var(0, ddof=1).sum(); Vo = B_.var(0, ddof=1).sum()
            C_ = sum(np.cov(A_[:, i], B_[:, i])[0, 1] for i in range(n)); den = Vf + Vo - 2 * C_
            al = float(np.clip((Vo - C_) / den, 0.0, 1.0)) if den > 1e-300 else 1.0
            Mg = al * A_ + (1 - al) * B_ - phi_s_bal[None]
    rhat = Mg.mean(0); Ue = phi_s_bal + rhat
    if S0 is not None and select:
        t_o = phi0_bal + (gain - g0) / n; d_ = tgt - t_o
        a_ = float(np.clip((Ue - t_o) @ d_ / max(float(d_ @ d_), 1e-300), 0.0, 1.0)); tgt = t_o + a_ * d_
    dev = Ue - tgt; c = 1.0
    if shrink:
        noise = (Mg.var(0, ddof=1).sum() / T + float(np.sum(getattr(S, "var_s", 0.0)))) if T >= 2 else np.inf
        c = max(0.0, 1.0 - noise / max(float(dev @ dev), 1e-300))
    return tgt + c * dev


def sl_res(G, B, rng):
    S = Scalar2Add(G)
    return _residual_pipeline(G, B, rng, S, use_oa=False, select=False, combo=False) if G.count < B else renorm(S.phi, G)


def sl_calm(G, B, rng):
    S = Scalar2Add(G)
    return _residual_pipeline(G, B, rng, S, use_oa=True, select=True, combo=True)


# ------------------------------------------------------------------------------------------ Stratified SVARM
def _svarm_size_dist(n):
    """P~(s) for s = 2..n-2 from Kolpaczki et al. (2024), Stratified SVARM."""
    s = np.arange(2, n - 1); H = lambda k: np.sum(1.0 / np.arange(1, k + 1))
    p = np.zeros(len(s)); L = math.log(n)
    if n % 2 == 0:
        h = H(n // 2 - 1) - 1
        for j, k in enumerate(s):
            p[j] = 1.0 / (n * L) if k == n // 2 else (n * L - 1) / (2 * min(k, n - k) * n * L * h)
    else:
        h = H((n - 1) // 2) - 1
        for j, k in enumerate(s):
            p[j] = 1.0 / (2 * min(k, n - k) * h)
    return s, p / p.sum()


def ssvarm(G, B, rng):
    n, full = G.n, G.full
    v0 = G.v(0); vN = G.v(full)
    vs = np.array([G.v(1 << i) for i in range(n)]); vl = np.array([G.v(full ^ (1 << i)) for i in range(n)])
    P = np.zeros((n, n)); M = np.zeros((n, n)); cP = np.zeros((n, n)); cM = np.zeros((n, n))  # [i, stratum l]
    for i in range(n):
        P[i, 0] = vs[i]; cP[i, 0] = 1                                   # phi+_{i,0} = v({i})
        M[i, 0] = v0; cM[i, 0] = 1                                      # phi-_{i,0} = v(0)
        M[i, 1] = (vs.sum() - vs[i]) / (n - 1); cM[i, 1] = 1            # phi-_{i,1}
        P[i, n - 2] = (vl.sum() - vl[i]) / (n - 1); cP[i, n - 2] = 1    # phi+_{i,n-2}
        M[i, n - 1] = vl[i]; cM[i, n - 1] = 1                           # phi-_{i,n-1}
        P[i, n - 1] = vN; cP[i, n - 1] = 1                              # phi+_{i,n-1}
    sz, pr = _svarm_size_dist(n)
    sP = np.zeros((n, n)); nP = np.zeros((n, n)); sM = np.zeros((n, n)); nM = np.zeros((n, n))
    tries = 0
    while G.count < B and tries < 50 * B:
        tries += 1
        s = int(rng.choice(sz, p=pr)); A = rng.choice(n, size=s, replace=False)
        m = sum(1 << int(j) for j in A)
        if m not in G.cache and G.count + 1 > B:
            break
        val = G.v(m); inA = np.zeros(n, bool); inA[A] = True
        sP[inA, s - 1] += val; nP[inA, s - 1] += 1
        sM[~inA, s] += val; nM[~inA, s] += 1
    for l in range(n):
        for (S_, N_, X, cX) in ((sP, nP, P, cP), (sM, nM, M, cM)):
            if cX[0, l] == 0:   # sampled stratum (not exact)
                X[:, l] = np.where(N_[:, l] > 0, S_[:, l] / np.maximum(N_[:, l], 1), np.nan)
    # strata never sampled for a client: fill by interpolation across sizes (the paper's warm-up would need >2n extra
    # evaluations per size, more than the small budgets allow)
    for X in (P, M):
        for i in range(n):
            row = X[i]; ok = ~np.isnan(row)
            if not ok.all():
                X[i] = np.interp(np.arange(n), np.flatnonzero(ok), row[ok])
    return renorm((P - M).mean(1), G)


# ------------------------------------------------------------------------------------------ Leverage SHAP
def levshap(G, B, rng):
    n, full = G.n, G.full
    v0 = G.v(0); vN = G.v(full); gain = vN - v0
    rows, ys, ws = [], [], []
    tries = 0
    while G.count < B and tries < 50 * B:
        tries += 1
        s = int(rng.integers(1, n)); A = rng.choice(n, size=s, replace=False)
        m = sum(1 << int(j) for j in A); mc = full ^ m
        need = (m not in G.cache) + (mc not in G.cache)
        if G.count + need > B:
            break
        for mm in (m, mc):
            z = np.array([(mm >> j) & 1 for j in range(n)], float); k = int(z.sum())
            # kernel weight / sampling prob  (sampling prob ∝ 1 / C(n,k)) ∝ 1 / (k (n-k))
            rows.append(z); ys.append(G.v(mm) - v0); ws.append(1.0 / (k * (n - k)))
    if not rows:
        return np.full(n, gain / n)
    Z = np.array(rows); y = np.array(ys); W = np.array(ws)
    # min sum W (y - Z phi)^2  s.t. 1'phi = gain   (KKT)
    A = Z.T @ (W[:, None] * Z) + 1e-10 * np.eye(n); b = Z.T @ (W * y)
    K = np.block([[A, np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
    sol = np.linalg.lstsq(K, np.concatenate([b, [gain]]), rcond=None)[0]
    return sol[:n]


# ------------------------------------------------------------------------------------------ IPSS
def ipss(G, B, rng):
    n, full = G.n, G.full
    G.v(full)                     # needed for renormalisation; reserved from the budget
    tot = 0; k = -1
    while k + 1 <= n and tot + math.comb(n, k + 1) <= B - 1:
        k += 1; tot += math.comb(n, k)
    ks = k
    from itertools import combinations
    for kk in range(ks + 1):
        for c in combinations(range(n), kk):
            G.v(sum(1 << j for j in c))
    # balanced sample P of size ks+1 coalitions (greedy: least-covered clients first, random tie-break)
    P = []; cnt = np.zeros(n); left = B - G.count; seen = set(); tries = 0
    if ks + 1 < n:
        while len(P) < left and tries < 20 * (left + 1):
            tries += 1
            order = np.lexsort((rng.random(n), cnt)); sel = order[:ks + 1]
            if tries > 1 and len(P) and sum(1 << int(j) for j in sel) in seen:
                sel = rng.choice(n, size=ks + 1, replace=False, p=None)
            m = sum(1 << int(j) for j in sel)
            if m in seen or m in G.cache:
                continue
            seen.add(m); P.append(m); cnt[sel] += 1; G.v(m)
    phi = np.zeros(n)
    for i in range(n):
        others = [j for j in range(n) if j != i]
        for kk in range(ks):     # strata |S| < k*  (all coalitions of size <= k* are evaluated)
            vals = [G.v(sum(1 << j for j in c) | (1 << i)) - G.v(sum(1 << j for j in c)) for c in combinations(others, kk)]
            phi[i] += np.mean(vals) / n
        mi = [m for m in P if (m >> i) & 1]
        if mi:                    # sampled stratum |S| = k*
            phi[i] += np.mean([G.v(m) - G.v(m ^ (1 << i)) for m in mi]) / n
    return renorm(phi, G)


# ------------------------------------------------------------------------------------------ regularised CV-beta
def cvbeta_reg(G, B, rng):
    n, full = G.n, G.full
    G.v(0); G.v(full)
    for i in range(n):
        G.v(1 << i)
    S = cv2.Surrogate(G.z0, G.Z, G.w, G.y, G.utility)
    phi_s = S.shapley_exact() if n <= 12 else S.shapley_mc(2000, rng)[0]
    MV, MS = [], []
    while True:
        p = rng.permutation(n); pref = cv2._perm_prefixes(p)
        if G.count + sum(1 for m in pref if m not in G.cache) > B:
            break
        sv = S.prefix_values(torch.as_tensor(p[None], device=G.Z.device))[0].double().cpu().numpy()
        pv, ps = G.v(0), S.u0; mv = np.zeros(n); ms = np.zeros(n)
        for k, (i, m) in enumerate(zip(p, pref)):
            vv = G.v(m); mv[i] = vv - pv; ms[i] = sv[k] - ps; pv, ps = vv, sv[k]
        MV.append(mv); MS.append(ms)
    if not MV:
        return renorm(phi_s, G)
    MV, MS = np.array(MV), np.array(MS); T = len(MV)
    if T < 2:
        return renorm(phi_s + MV.mean(0) - MS.mean(0), G)
    va = MS.var(0, ddof=1); cv = np.array([np.cov(MS[:, i], MV[:, i])[0, 1] for i in range(n)])
    lam = va.mean() + 1e-15
    beta = np.clip((cv + lam) / (va + lam), 0.0, 2.0)
    est = beta * phi_s + (MV - beta * MS).mean(0)
    return renorm(est, G)


# ------------------------------------------------------------------------------------------ more same-evaluation scalar baselines
def loo_r(G, B=None, rng=None):
    """Leave-one-out values v(N) - v(N\\i), additively renormalised (n+1 coalitions)."""
    n, full = G.n, G.full
    return renorm(np.array([G.v(full) - G.v(full ^ (1 << i)) for i in range(n)]), G)


def ks_same(G, B=None, rng=None):
    """KernelSHAP restricted to the 2n+2 coalitions of the CALM fit: efficiency-constrained additive fit with Shapley-kernel
    weights (sizes 1 and n-1 carry equal weight)."""
    n, full = G.n, G.full
    v0, gain, a, loo = _base(G)
    Z = np.vstack([np.eye(n), 1 - np.eye(n)]); y = np.concatenate([a, loo])
    A = Z.T @ Z; b = Z.T @ y
    K = np.block([[A, np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
    return np.linalg.solve(K, np.concatenate([b, [gain]]))[:n]


class ScalarCurv:
    """The CALM functional form applied to scalar utilities instead of logits:
         s(S) = sum_S a_i v~_i - 1/2 sum_S a_i (1 - a_i) gamma_i,  a_i = w_i / w_S,  v~_i = v({i}) - v(0),
       gamma (n scalars) fitted by ridge LS on the same n LOO coalitions and N.  gamma = 0 gives utility averaging (UA)."""

    def __init__(s, G, fit=True, ridge=1e-6, rng=None, Ts=2000):
        n, full = G.n, G.full; s.n = n; s.w = np.asarray(G.w, float); s.var_s = np.zeros(n)
        s.u0, gN, s.vt, loo = _base(G)
        s.gamma = np.zeros(n)
        if fit:
            rows, R = [], []
            for m in [full ^ (1 << i) for i in range(n)] + [full]:
                idx = cv2.bits_of(m, n); al = np.zeros(n); al[idx] = s.w[idx] / s.w[idx].sum()
                rows.append(-0.5 * al * (1 - al)); R.append(G.v(m) - s.u0 - al @ s.vt)
            M = np.array(rows); s.gamma = np.linalg.solve(M.T @ M + ridge * np.eye(n), M.T @ np.array(R))
        if n > 14:
            # surrogate SV by antithetic permutation pairs (as cv2.Surrogate.shapley_mc), prefixes by cumulative sums
            s.tab = None; rng = rng if rng is not None else np.random.default_rng(0)
            s.gain = float(s.prefix(np.arange(n))[-1] - s.u0); tot = np.zeros(n); sq = np.zeros(n); k = 0
            for _ in range(Ts // 2):
                p = rng.permutation(n); pair = np.zeros(n)
                for q in (p, p[::-1]):
                    u = s.prefix(q); mg = np.diff(np.concatenate([[s.u0], u])); pair[q] += 0.5 * mg
                tot += pair; sq += pair ** 2; k += 1
            s.phi = tot / k; s.var_s = (sq / k - s.phi ** 2) / max(k - 1, 1)
            return
        masks = np.arange(1 << n); bits = ((masks[:, None] >> np.arange(n)) & 1).astype(float)
        W = bits @ s.w; al = np.where(W[:, None] > 0, bits * s.w / np.maximum(W[:, None], 1e-300), 0.0)
        s.tab = s.u0 + al @ s.vt - 0.5 * (al * (1 - al)) @ s.gamma
        if s.tab is not None:
            s.tab[0] = s.u0
            from flv.games import exact_shapley
            s.phi = exact_shapley(s.tab, n); s.gain = s.tab[-1] - s.u0

    def value(s, m):
        return float(s.tab[m])

    def prefix(s, perm):
        if s.tab is None:   # s(S) = u0 + sum w v~ / W - 1/2 (sum w gamma / W - sum w^2 gamma / W^2), cumulative along perm
            perm = np.asarray(perm, int); w = s.w[perm]; W = np.cumsum(w)
            return s.u0 + np.cumsum(w * s.vt[perm]) / W - 0.5 * (np.cumsum(w * s.gamma[perm]) / W - np.cumsum(w * w * s.gamma[perm]) / W ** 2)
        out = []; m = 0
        for i in perm:
            m |= 1 << int(i); out.append(s.tab[m])
        return np.array(out)


def ua_r(G, B=None, rng=None):
    return renorm(ScalarCurv(G, fit=False, rng=rng).phi, G)


def sc_curv(G, B=None, rng=None):
    return renorm(ScalarCurv(G, rng=rng).phi, G)


def sc_curv_res(G, B, rng):
    S = ScalarCurv(G, rng=rng)
    return _residual_pipeline(G, B, rng, S, use_oa=False, select=False, combo=False) if G.count < B else renorm(S.phi, G)


def sc_curv_calm(G, B, rng):
    return _residual_pipeline(G, B, rng, ScalarCurv(G, rng=rng), use_oa=True, select=True, combo=True)
