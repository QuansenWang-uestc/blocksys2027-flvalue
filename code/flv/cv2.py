"""Round 3 estimators on a *logit oracle*.

A logit oracle G exposes: n, w (aggregation weights), y (validation labels), utility ('acc'|'loss'),
G.logits(mask) -> (m, K) torch tensor (counted, cached), G.count (distinct coalitions evaluated), G.full.
Masks are Python ints (bit i = client i), valid for any n.

CALM (curvature-aware logit surrogate + shrunk residual), the R3 method:
  1. cached outputs z_i of the n local models (= singleton coalitions) and z_0 (current global model);
  2. evaluate the n leave-one-out coalitions; fit per-client logit-curvature vectors g_i of the second-order model
         z(S) = sum_{i in S} a_i z_i - 1/2 sum_{i in S} a_i (1 - a_i) g_i,   a_i = w_i / sum_{j in S} w_j
     by least squares on the logits of {N \\ {i}} and N (every evaluation reveals an m x K logit matrix);
  3. Shapley value of the surrogate game s(S) = U(z(S)) by permutation sampling with prefix sums (no network passes);
  4. permutation sampling of the residual game r = v - s with the remaining budget;
  5. budget-balanced positive-part James-Stein shrinkage of the residual correction toward its (exact) mean.
Every realisation satisfies sum_i phi_i = v(N) - v(empty).
"""
import math, time, numpy as np, torch
from .games import utility_from_logits


def bits_of(m, n):
    return [i for i in range(n) if (m >> i) & 1]


def U(lg, y, utility):
    return utility_from_logits(lg, y, utility)


# ----------------------------------------------------------------------------------------------- surrogate model
class Surrogate:
    """Second-order logit surrogate. g is None -> plain output averaging (OA)."""

    def __init__(self, z0, Z, w, y, utility, g=None):
        self.z0, self.Z, self.y, self.utility = z0, Z, y, utility        # Z: (n, m, K)
        self.w = torch.as_tensor(w, dtype=Z.dtype, device=Z.device); self.g = g
        self.n = Z.shape[0]
        self.u0 = float(U(z0[None], y, utility)[0])

    def logits(self, m):
        idx = bits_of(m, self.n)
        if not idx:
            return self.z0
        a = self.w[idx] / self.w[idx].sum()
        z = torch.einsum("i,imk->mk", a, self.Z[idx])
        if self.g is not None:
            z = z - 0.5 * torch.einsum("i,imk->mk", a * (1 - a), self.g[idx])
        return z

    def value(self, m):
        return self.u0 if m == 0 else float(U(self.logits(m)[None], self.y, self.utility)[0])

    def prefix_values(self, perms):
        """perms: (b, n) long tensor -> (b, n) surrogate utilities of the prefixes (prefix sums, no loops over n)."""
        w = self.w[perms]                                    # (b, n)
        W = w.cumsum(1)
        num = (w[:, :, None, None] * self.Z[perms]).cumsum(1)
        z = num / W[:, :, None, None]
        if self.g is not None:
            G = self.g[perms]
            s1 = (w[:, :, None, None] * G).cumsum(1) / W[:, :, None, None]
            s2 = ((w ** 2)[:, :, None, None] * G).cumsum(1) / (W ** 2)[:, :, None, None]
            z = z - 0.5 * (s1 - s2)
        return U(z, self.y, self.utility)                     # (b, n)

    def shapley_mc(self, T, rng, batch=32):
        """Permutation MC (antithetic pairs) of the surrogate game; returns (phi, var_of_mean, n_perm)."""
        n = self.n; dev = self.Z.device; tot = torch.zeros(n, dtype=torch.float64, device=dev)
        sq = torch.zeros(n, dtype=torch.float64, device=dev); done = 0
        while done < T:
            b = max(2, min(batch, T - done)) // 2
            p = torch.as_tensor(np.stack([rng.permutation(n) for _ in range(b)]), device=dev)
            p = torch.cat([p, p.flip(1)])
            u = self.prefix_values(p).double()
            prev = torch.cat([torch.full((len(p), 1), self.u0, dtype=torch.float64, device=dev), u[:, :-1]], 1)
            mg = torch.zeros_like(u).scatter_(1, p, u - prev)                 # marginals indexed by client
            pair = 0.5 * (mg[:b] + mg[b:])                                     # antithetic pair means
            tot += pair.sum(0); sq += (pair ** 2).sum(0); done += 2 * b
        k = done // 2; mean = tot / k
        return mean.cpu().numpy(), ((sq / k - mean ** 2) / max(k - 1, 1)).cpu().numpy(), done

    def shapley_exact(self):
        """Exact Shapley of the surrogate (n <= 14) via the full table."""
        from .games import exact_shapley
        n = self.n; tab = np.array([self.value(m) for m in range(1 << n)])
        return exact_shapley(tab, n)


def fit_curvature(G, masks, ridge=1e-6):
    """Least-squares fit of g (n, m, K) from evaluated coalitions `masks` (their logits come from G.logits)."""
    n = G.n; w = torch.as_tensor(G.w, dtype=G.Z.dtype, device=G.Z.device)
    rows, R = [], []
    for m in masks:
        idx = bits_of(m, n); a = torch.zeros(n, dtype=G.Z.dtype, device=G.Z.device)
        a[idx] = w[idx] / w[idx].sum()
        oa = torch.einsum("i,imk->mk", a, G.Z)
        rows.append(-0.5 * a * (1 - a)); R.append((G.logits(m) - oa).reshape(-1))
    M = torch.stack(rows).double(); R = torch.stack(R).double()
    A = M.T @ M + ridge * torch.eye(n, dtype=torch.float64, device=M.device)
    g = torch.linalg.solve(A, M.T @ R)
    return g.to(G.Z.dtype).reshape(G.Z.shape)


# ----------------------------------------------------------------------------------------------- estimators
def _perm_prefixes(perm):
    m = 0; out = []
    for i in perm:
        m |= 1 << int(i); out.append(m)
    return out


def fit_masks(n, design, full):
    """Coalitions whose logits fit the curvature vectors (always plus N). Deterministic given n and design."""
    loo = [full ^ (1 << i) for i in range(n)]
    pairs = [(1 << i) | (1 << ((i + 1) % n)) for i in range(n)]
    if design == "loo":
        return loo
    if design == "pairs":
        return pairs
    if design == "loo+pairs":
        return loo + pairs
    if design == "strat":   # n coalitions, sizes log-uniform in [2, n-1], members uniform (fixed stream)
        r = np.random.default_rng(12345); out = []
        while len(out) < n:
            k = int(round(np.exp(r.uniform(np.log(2), np.log(n - 1)))))
            m = sum(1 << int(j) for j in r.choice(n, size=k, replace=False))
            if m not in out:
                out.append(m)
        return out
    raise ValueError(design)


def calm(G, B, rng, Ts=None, shrink=True, fit=True, exact_sur=None, return_info=False, combo=False, select=False, design="loo"):
    """CALM. Budget B counts distinct coalition evaluations (incl. empty, N, singletons, leave-one-outs)."""
    n, full = G.n, G.full
    v = lambda m: G.v(m)
    v(0); v(full)
    for i in range(n):
        v(1 << i)
    info = {}
    g = None
    fm = fit_masks(n, design, full) if fit else []
    if fit and G.count + sum(1 for m in fm if m not in G.cache) <= B:
        for m in fm:
            v(m)
        g = fit_curvature(G, fm + [full])
    S = Surrogate(G.z0, G.Z, G.w, G.y, G.utility, g)
    exact_sur = (n <= 12) if exact_sur is None else exact_sur
    t0 = time.time()
    if exact_sur:
        phi_s = S.shapley_exact(); var_s = np.zeros(n)
    else:
        phi_s, var_s, _ = S.shapley_mc(Ts or 2000, rng)
    info["t_sur"] = time.time() - t0
    gain = v(full) - v(0); s_gain = S.value(full) - S.u0
    rbar = (gain - s_gain) / n                       # exact mean of the residual Shapley vector
    # residual permutations (with combo: also the residual of the plain OA surrogate on the same coalitions, free)
    S0 = Surrogate(G.z0, G.Z, G.w, G.y, G.utility) if ((combo or select) and g is not None) else None
    margs, margs0 = [], []
    while True:
        p = rng.permutation(n); pref = _perm_prefixes(p)
        new = sum(1 for m in pref if m not in G.cache)
        if G.count + new > B:
            break
        pt = torch.as_tensor(p[None], device=G.Z.device)
        sv = S.prefix_values(pt)[0].double().cpu().numpy()
        sv0 = S0.prefix_values(pt)[0].double().cpu().numpy() if S0 is not None else None
        prev_r = v(0) - S.u0; prev0 = prev_r; mg = np.zeros(n); mg0 = np.zeros(n)
        for k, (i, m) in enumerate(zip(p, pref)):
            vm = v(m); r = vm - sv[k]; mg[i] = r - prev_r; prev_r = r
            if S0 is not None:
                r0 = vm - sv0[k]; mg0[i] = r0 - prev0; prev0 = r0
        margs.append(mg); margs0.append(mg0)
    T = len(margs); info["T"] = T
    if T == 0:
        return (phi_s + (gain - phi_s.sum()) / n, info) if return_info else phi_s + (gain - phi_s.sum()) / n
    Mg = np.array(margs); rhat = Mg.mean(0)
    # exact mean restores budget balance also for the MC surrogate part
    phi_s_bal = phi_s - phi_s.mean() + s_gain / n
    if S0 is not None:
        phi0 = S0.shapley_exact() if exact_sur else S0.shapley_mc(Ts or 2000, rng)[0]
        g0 = S0.value(full) - S0.u0; phi0_bal = phi0 - phi0.mean() + g0 / n
        Mg0 = np.array(margs0)
    if S0 is not None and combo and T >= 2:
        # two unbiased estimates from the same permutations; variance-minimising convex weight (Goldwasser-Hooker style)
        A_ = phi_s_bal[None] + Mg; B_ = phi0_bal[None] + Mg0          # per-permutation unbiased estimates
        Vf = A_.var(0, ddof=1).sum(); Vo = B_.var(0, ddof=1).sum()
        C_ = sum(np.cov(A_[:, i], B_[:, i])[0, 1] for i in range(n))
        den = Vf + Vo - 2 * C_
        al = float(np.clip((Vo - C_) / den, 0.0, 1.0)) if den > 1e-300 else 1.0
        info["alpha"] = al
        Mg = al * A_ + (1 - al) * B_ - phi_s_bal[None]                # combined, expressed as deviation from phi_s_bal
        rhat = Mg.mean(0)
    dev = rhat - rbar
    Ue = phi_s_bal + rhat                       # unbiased (up to surrogate-MC noise), budget balanced
    tgt = phi_s_bal + rbar                      # renormalised fitted surrogate
    if S0 is not None and select:
        # data-chosen shrinkage target on the segment [renormalised OA, renormalised fitted surrogate]:
        # argmin_a ||Ue - t(a)||^2; the noise term of this criterion does not depend on a, so it is valid for T = 1.
        t_o = phi0_bal + (gain - g0) / n; d_ = tgt - t_o
        a_ = float(np.clip((Ue - t_o) @ d_ / max(float(d_ @ d_), 1e-300), 0.0, 1.0))
        tgt = t_o + a_ * d_; info["a_target"] = a_
    dev = Ue - tgt
    c = 1.0
    if shrink:
        noise = (Mg.var(0, ddof=1).sum() / T + var_s.sum()) if T >= 2 else np.inf
        c = max(0.0, 1.0 - noise / max(float(dev @ dev), 1e-300))
    info["c"] = c
    est = tgt + c * dev
    return (est, info) if return_info else est


def oa_renorm(G, B=None, rng=None, Ts=None, mode="add"):
    n, full = G.n, G.full
    G.v(0); G.v(full)
    for i in range(n):
        G.v(1 << i)
    S = Surrogate(G.z0, G.Z, G.w, G.y, G.utility)
    phi = S.shapley_exact() if n <= 12 else S.shapley_mc(Ts or 2000, rng)[0]
    gain = G.v(full) - G.v(0)
    if mode == "prop":   # proportional rescaling (undefined if the surrogate gain is 0)
        return phi * (gain / phi.sum()) if abs(phi.sum()) > 1e-12 else phi + (gain - phi.sum()) / n
    return phi + (gain - phi.sum()) / n


def owen(G, B, rng, Q=None):
    """Owen sampling (Okhrati & Lipani 2021), halved: q on a midpoint grid of [0, 1/2] and complement coalitions.
    Each (q, i) sample costs <= 4 evaluations (S, S+i, complement, complement+i)."""
    n, full = G.n, G.full
    v0 = G.v(0); vN = G.v(full)
    per = max(1, (B - 2) // (4 * n)); Q = Q or per
    qs = (np.arange(Q) + 0.5) / Q * 0.5
    phi = np.zeros(n); cnt = np.zeros(n)
    for q in qs:
        for i in range(n):
            inc = rng.random(n) < q; inc[i] = False
            m = sum(1 << int(j) for j in np.flatnonzero(inc)); mc = (full ^ m) & ~(1 << i)
            need = sum(1 for x in (m, m | (1 << i), mc, mc | (1 << i)) if x not in G.cache)
            if G.count + need > B:
                continue
            phi[i] += 0.5 * ((G.v(m | (1 << i)) - G.v(m)) + (G.v(mc | (1 << i)) - G.v(mc))); cnt[i] += 1
    return phi / np.maximum(cnt, 1)


def regmc(G, B, rng):
    """Regression-adjusted MC (Witter et al. 2025 style): half the budget fits an additive surrogate by paired
    kernel-weighted regression (its Shapley values are its coefficients), the other half runs permutation MC on the
    residual game. Budget balanced by construction of the efficiency-constrained fit."""
    from .estimators import kernelshap
    n, full = G.n, G.full
    v0 = G.v(0); vN = G.v(full)
    class Half:
        def __init__(s): s.n, s.full = n, full
        def v(s, m): return G.v(m)
        @property
        def count(s): return G.count
    beta = kernelshap(Half(), 2 + (B - 2) // 2, rng)
    lin = lambda m: v0 + sum(beta[j] for j in bits_of(m, n))
    res = np.zeros(n); T = 0
    while True:
        p = rng.permutation(n); pref = _perm_prefixes(p)
        if G.count + sum(1 for m in pref if m not in G.cache) > B:
            break
        prev = 0.0
        for i, m in zip(p, pref):
            r = G.v(m) - lin(m); res[i] += r - prev; prev = r
        T += 1
    return beta + (res / T if T else 0.0)


def renorm(est, G):
    return est + (G.v(G.full) - G.v(0) - est.sum()) / G.n


def cvbeta(G, B, rng, Ts=None):
    """Control variate with a fitted per-client coefficient (Goldwasser & Hooker 2024 style) on the OA surrogate:
    phi_i = beta_i phi_i(s) + mean(marg_v - beta_i marg_s), beta_i = cov/var of the permutation marginals.
    Not budget balanced in general; we renormalise additively."""
    n, full = G.n, G.full
    G.v(0); G.v(full)
    for i in range(n):
        G.v(1 << i)
    S = Surrogate(G.z0, G.Z, G.w, G.y, G.utility)
    phi_s = S.shapley_exact() if n <= 12 else S.shapley_mc(Ts or 2000, rng)[0]
    MV, MS = [], []
    while True:
        p = rng.permutation(n); pref = _perm_prefixes(p)
        if G.count + sum(1 for m in pref if m not in G.cache) > B:
            break
        sv = S.prefix_values(torch.as_tensor(p[None], device=G.Z.device))[0].double().cpu().numpy()
        pv, ps = G.v(0), S.u0; mv = np.zeros(n); ms = np.zeros(n)
        for k, (i, m) in enumerate(zip(p, pref)):
            vv = G.v(m); mv[i] = vv - pv; ms[i] = sv[k] - ps; pv, ps = vv, sv[k]
        MV.append(mv); MS.append(ms)
    if len(MV) < 2:
        est = phi_s + (np.array(MV).mean(0) - np.array(MS).mean(0) if MV else 0.0)
    else:
        MV, MS = np.array(MV), np.array(MS); est = np.zeros(n)
        for i in range(n):
            va = MS[:, i].var(ddof=1)
            b = 1.0 if va < 1e-15 else float(np.cov(MS[:, i], MV[:, i])[0, 1] / va)
            est[i] = b * phi_s[i] + np.mean(MV[:, i] - b * MS[:, i])
    return renorm(est, G)
