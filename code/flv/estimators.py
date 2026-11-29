"""Shapley estimators for the per-round FL game. Every estimator takes a counting oracle G (G.v(mask), G.count,
G.n, G.full) and a budget B of distinct utility evaluations; a sampling unit starts only if its worst-case cost fits."""
import numpy as np


def _prefix_masks(perm):
    m = 0; out = []
    for i in perm:
        m |= 1 << int(i); out.append(m)
    return out


def exact(G, *_):
    from .games import shapley_weights
    n = G.n; w = shapley_weights(n); phi = np.zeros(n)
    for S in range(1 << n):
        k = bin(S).count("1")
        for i in range(n):
            if not (S >> i) & 1:
                phi[i] += w[k] * (G.v(S | (1 << i)) - G.v(S))
    return phi


def loo(G, B=None, rng=None):
    vN = G.v(G.full)
    return np.array([vN - G.v(G.full ^ (1 << i)) for i in range(G.n)])


def mc(G, B, rng):
    n = G.n; phi = np.zeros(n); T = 0; v0 = G.v(0); G.v(G.full)
    while G.count + (n - 1) <= B:
        perm = rng.permutation(n); prev = v0
        for i, m in zip(perm, _prefix_masks(perm)):
            val = G.v(m); phi[i] += val - prev; prev = val
        T += 1
    return phi / max(T, 1)


def antithetic(G, B, rng):
    n = G.n; phi = np.zeros(n); T = 0; v0 = G.v(0); G.v(G.full)
    while G.count + 2 * (n - 1) <= B:
        p = rng.permutation(n)
        for perm in (p, p[::-1]):
            prev = v0
            for i, m in zip(perm, _prefix_masks(perm)):
                val = G.v(m); phi[i] += val - prev; prev = val
            T += 1
    return phi / max(T, 1)


def tmc(G, B, rng, tol=0.01, patience=5):
    """TMC-Shapley (Ghorbani & Zou 2019): truncate a permutation once the prefix score stays within
    tol*|v(N)| of the full score for more than `patience` consecutive positions (authors' code defaults)."""
    n = G.n; phi = np.zeros(n); T = 0; v0 = G.v(0); vN = G.v(G.full)
    while G.count + (n - 1) <= B:
        perm = rng.permutation(n); prev = v0; cnt = 0; trunc = False
        for i, m in zip(perm, _prefix_masks(perm)):
            if trunc:
                val = prev
            else:
                val = G.v(m)
                if abs(vN - val) <= tol * abs(vN):
                    cnt += 1
                    if cnt > patience:
                        trunc = True
                else:
                    cnt = 0
            phi[i] += val - prev; prev = val
        T += 1
    return phi / max(T, 1)


def gtg(G, B, rng, eps=1e-3, conv=0.05, last_k=10):
    """GTG-Shapley (Liu et al. 2022): between-round truncation, guided first position, within-round truncation,
    convergence criterion of their Eq. (10)."""
    n = G.n; phi = np.zeros(n); v0 = G.v(0); vN = G.v(G.full)
    if abs(vN - v0) <= eps:
        return phi
    k = 0; hist = []
    while G.count + (n - 1) <= B:
        k += 1
        first = (k - 1) % n
        rest = [j for j in rng.permutation(n) if j != first]
        perm = np.array([first] + rest); prev = v0
        for i, m in zip(perm, _prefix_masks(perm)):
            val = G.v(m) if abs(vN - prev) >= eps else prev
            phi[i] = (k - 1) / k * phi[i] + (val - prev) / k
            prev = val
        hist.append(phi.copy())
        if k > last_k:
            num = sum(np.abs(hist[-1] - hist[-1 - mm]) / np.maximum(np.abs(hist[-1]), 1e-12) for mm in range(1, last_k + 1))
            if float(np.sum(num)) / (n * last_k) < conv:
                break
    return phi


def kernelshap(G, B, rng):
    """KernelSHAP (Lundberg & Lee 2017) with paired sampling and exact efficiency constraint (Covert & Lee 2021)."""
    n = G.n; v0 = G.v(0); vN = G.v(G.full)
    ks = np.arange(1, n); p = (n - 1) / (ks * (n - ks)); p /= p.sum()
    Zs, ys = [], []
    while G.count + 2 <= B:
        k = rng.choice(ks, p=p); idx = rng.choice(n, size=k, replace=False)
        z = np.zeros(n); z[idx] = 1
        for zz in (z, 1 - z):
            m = int(np.sum((zz > 0) * (1 << np.arange(n)))) if n <= 62 else sum(1 << int(j) for j in np.flatnonzero(zz > 0))
            Zs.append(zz); ys.append(G.v(m) - v0)
    if not Zs:
        return np.full(n, (vN - v0) / n)
    Z = np.array(Zs); y = np.array(ys)
    A = Z.T @ Z / len(Z); b = Z.T @ y / len(Z)
    Ai = np.linalg.pinv(A); one = np.ones(n)
    lam = (one @ Ai @ b - (vN - v0)) / (one @ Ai @ one)
    return Ai @ (b - lam * one)


def oa_sv(G, B=None, rng=None):
    """Output-averaging surrogate alone (needs v(empty) and the n local-model outputs)."""
    G.v(0)
    for i in range(G.n):
        G.v(1 << i)
    return np.array(G.phi_s, dtype=float)


def cv(G, B, rng, anti=False, beta=None):
    """CV-Shapley: phi(s) exact/cheap + permutation MC on the residual game r = v - s."""
    n = G.n; v0 = G.v(0); vN = G.v(G.full)
    for i in range(n):
        G.v(1 << i)
    r = lambda m: G.v(m) - G.s(m)
    r0 = v0 - G.s(0)
    res = np.zeros(n); T = 0
    cost = (2 if anti else 1) * (n - 2)
    margs_v, margs_s, who = [], [], []
    while G.count + cost <= B:
        p = rng.permutation(n)
        for perm in ((p, p[::-1]) if anti else (p,)):
            prev = r0; prev_s = G.s(0)
            for i, m in zip(perm, _prefix_masks(perm)):
                val = r(m); res[i] += val - prev
                if beta == "plugin":
                    sv = G.s(m); margs_s.append(sv - prev_s); margs_v.append((val + sv) - (prev + prev_s)); who.append(i); prev_s = sv
                prev = val
            T += 1
    if T == 0:
        return np.array(G.phi_s, dtype=float)
    if beta == "plugin":
        ms, mv, wh = np.array(margs_s), np.array(margs_v), np.array(who)
        phi = np.zeros(n)
        for i in range(n):
            a, b = ms[wh == i], mv[wh == i]
            bt = 1.0 if len(a) < 2 or np.var(a) < 1e-15 else float(np.cov(a, b)[0, 1] / np.var(a, ddof=1))
            phi[i] = bt * G.phi_s[i] + np.mean(b - bt * a)
        return phi
    return np.asarray(G.phi_s, dtype=float) + res / T


METHODS = {
    "mc": mc, "anti": antithetic, "tmc": tmc, "gtg": gtg, "gtg01": lambda G, B, rng: gtg(G, B, rng, eps=1e-2),
    "kernel": kernelshap, "cv": cv, "cv_anti": lambda G, B, rng: cv(G, B, rng, anti=True),
    "cv_beta": lambda G, B, rng: cv(G, B, rng, beta="plugin"),
}
FIXED = {"loo": loo, "oa": oa_sv}
