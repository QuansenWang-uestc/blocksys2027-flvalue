"""Game oracles (table-backed for n<=12, live for larger n) and exact Shapley utilities."""
import math, numpy as np, torch, torch.nn.functional as F


def shapley_weights(n):
    return np.array([math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) for k in range(n)])


def exact_shapley(table, n):
    """table: array of length 2^n indexed by bitmask."""
    full = 1 << n; masks = np.arange(full); w = shapley_weights(n)
    pc = np.array([bin(m).count("1") for m in masks])
    phi = np.zeros(n)
    for i in range(n):
        S = masks[(masks >> i) & 1 == 0]
        phi[i] = np.sum(w[pc[S]] * (table[S | (1 << i)] - table[S]))
    return phi


def utility_from_logits(lg, y, utility):
    """lg: (..., m, K) torch; returns (...) utility (accuracy or negative mean CE)."""
    if utility == "acc":
        return (lg.argmax(-1) == y).float().mean(-1)
    lp = torch.log_softmax(lg, -1)
    nll = -lp.gather(-1, y.expand(lg.shape[:-1]).unsqueeze(-1)).squeeze(-1)
    return -nll.mean(-1)


def surrogate_table(z0, zi, w, y, n, utility, chunk=128):
    """s(S) = U(sum_{i in S} a_i(S) z_i), s(empty) = U(z0), for all 2^n masks."""
    full = 1 << n; Z = torch.as_tensor(zi, dtype=torch.float32); yv = torch.as_tensor(y)
    wt = torch.as_tensor(w, dtype=torch.float32); out = np.zeros(full, np.float64)
    for c0 in range(0, full, chunk):
        ms = torch.arange(c0, min(full, c0 + chunk))
        bits = ((ms[:, None] >> torch.arange(n)) & 1).float(); coef = bits * wt
        s = coef.sum(1, keepdim=True); coef = torch.where(s > 0, coef / s.clamp_min(1e-12), coef)
        lg = torch.einsum("cn,nmk->cmk", coef, Z)
        u = utility_from_logits(lg, yv, utility).double().numpy()
        out[c0:c0 + len(ms)] = u
    out[0] = float(utility_from_logits(torch.as_tensor(z0, dtype=torch.float32)[None], yv, utility)[0])
    return out


def surrogate_phi_mc(z0, zi, w, y, utility, T, rng, batch=16):
    """Permutation-MC Shapley of the surrogate game (cheap: no network passes). Returns (phi, n_perm)."""
    n = len(w); Z = torch.as_tensor(zi, dtype=torch.float32); yv = torch.as_tensor(y)
    wt = torch.as_tensor(w, dtype=torch.float32)
    u0 = float(utility_from_logits(torch.as_tensor(z0, dtype=torch.float32)[None], yv, utility)[0])
    phi = np.zeros(n); sq = np.zeros(n); done = 0
    while done < T:
        b = min(batch, T - done)
        perms = torch.as_tensor(np.stack([rng.permutation(n) for _ in range(b)]))
        wz = (wt[perms][:, :, None, None] * Z[perms]).cumsum(1)
        cw = wt[perms].cumsum(1)
        u = utility_from_logits(wz / cw[:, :, None, None], yv, utility).double().numpy()  # (b, n)
        prev = np.concatenate([np.full((b, 1), u0), u[:, :-1]], 1)
        marg = u - prev
        for r in range(b):
            phi[perms[r].numpy()] += marg[r]; sq[perms[r].numpy()] += marg[r] ** 2
        done += b
    mean = phi / T
    return mean, (sq / T - mean ** 2) / max(T - 1, 1)


class TableGame:
    """Counting oracle backed by a full utility table; surrogate values are free (computed from cached outputs)."""

    def __init__(self, vtab, stab, n, phi_s):
        self.vtab, self.stab, self.n, self.phi_s = vtab, stab, n, phi_s
        self.full = (1 << n) - 1; self.seen = set()

    def v(self, m):
        if m not in self.seen:
            self.seen.add(m)
        return float(self.vtab[m])

    def s(self, m):
        return float(self.stab[m])

    @property
    def count(self):
        return len(self.seen)

    def reset(self):
        self.seen = set()
