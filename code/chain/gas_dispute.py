"""Value disputes of CalmLedger: the statistics tree and the on-chain aggregation that make the posted values a
challengeable function of the committed trace (accuracy utility).
n = 10: real FMNIST dev round (exact mode, B = 5n). The honest server posts the values of the integer pipeline; they
are compared with the float CALM of the experiments (code/flv/cv2.py, same residual permutations). Honest challenges
must revert; each kind of manipulation must void its round:
  wrong values with a correct trace (challengeAggregate), a falsified correct-count in a leaf (challengeLeafPop), an
  internal node that is not the sum of its children (challengeNode), a wrong number of residual permutations
  (challengeBudget), a residual permutation that does not end at vN (challengeLeafShape), a curvature that violates the
  normal equations of the fit on the committed leave-one-out logits (challengeFit).
n = 50 / 100: sampled mode (Ts = 2000), synthetic rows and bit maps of the real size (gas only).
Writes results/chain/gas_dispute.json."""
import json, os, sys, glob, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("SOLCX_BINARY_PATH", os.path.join(os.path.dirname(HERE), ".solcx"))
import solcx
from eth_tester import EthereumTester, PyEVMBackend
from eth_tester.exceptions import TransactionFailed
from eth_abi import encode, decode
from eth_utils import function_signature_to_4byte_selector as sel, keccak, to_checksum_address

art = solcx.compile_source(open(os.path.join(HERE, "CalmLedger.sol")).read(), output_values=["abi", "bin", "bin-runtime"],
                           solc_version="0.8.24", optimize=True, optimize_runs=200, via_ir=True)["<stdin>:CalmLedger"]
SCALE = 1000; N_VAL = 1000; K = 10; TS = 2000; Q = 10**18
POST_SIG = "postEstimate(uint256,int256[],int256,bytes32,bytes32,(uint32,uint32,uint32,uint32,uint32,uint32))"
POST_TY = ["uint256", "int256[]", "int256", "bytes32", "bytes32", "(uint32,uint32,uint32,uint32,uint32,uint32)"]
PATH_T = "(uint256,bytes32[],bytes32[])"


def perm_of(seed, tag, t, n):
    p = list(range(n))
    for j in range(n - 1, 0, -1):
        k = int.from_bytes(keccak(seed + bytes([tag]) + t.to_bytes(32, "big") + j.to_bytes(32, "big")), "big") % (j + 1)
        p[j], p[k] = p[k], p[j]
    return p


def merkle(leaves):          # sorted-pair tree of the trace (as in gas_calm.py)
    layers = [leaves]
    while len(layers[-1]) > 1:
        L = layers[-1]; nxt = []
        for i in range(0, len(L), 2):
            if i + 1 == len(L):
                nxt.append(L[i])
            else:
                a, b = sorted([L[i], L[i + 1]]); nxt.append(keccak(a + b))
        layers.append(nxt)
    return layers


def mproof(layers, idx):
    pr = []
    for L in layers[:-1]:
        if (idx ^ 1) < len(L):
            pr.append(L[idx ^ 1])
        idx //= 2
    return pr


def sdiv(a, b):              # Solidity signed division (truncation toward zero)
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def fact(a):
    f = 1
    for i in range(2, a + 1):
        f *= i
    return f


def u32b(xs):
    return b"".join(int(x).to_bytes(4, "big") for x in xs)


def budget_T(seed, n, B):
    cnt = 2 * n + 2; seen = set(); t = 0
    while True:
        p = perm_of(seed, 2, t, n); mask = 0; new = []
        for k in range(n - 2):
            mask |= 1 << p[k]
            if k >= 1 and mask not in seen:
                new.append(mask)
        if cnt + len(new) > B:
            return t
        cnt += len(new); seen.update(new); t += 1


class Ctx:
    def __init__(s, n, seed, T, Ts, v0, vN):
        s.n, s.seed, s.T, s.Ts, s.v0, s.vN = n, seed, T, Ts, v0, vN
        s.exact = n <= 12
        s.Lsur = 2 * ((1 << n) - 1) if s.exact else Ts
        s.L = s.Lsur + T; s.D = 0
        while (1 << s.D) < s.L:
            s.D += 1
        s.dim = 8 * n + 2

    def leaf_vec(s, j, pl):
        """mirror of CalmLedger.leafVec; pl = list of ints (the uint32 payload)"""
        n = s.n; v = [0] * s.dim
        if j >= s.L:
            return v
        if j < s.Lsur and s.exact:
            h = (1 << n) - 1; kind = 0 if j < h else 1; mask = (j % h) + 1; pop = pl[0]; sz = bin(mask).count("1")
            wIn = fact(sz - 1) * fact(n - sz); wOut = fact(sz) * fact(n - 1 - sz) if sz < n else 0
            for i in range(n):
                v[kind * n + i] = wIn * pop if (mask >> i) & 1 else -wOut * pop
            if mask == h:
                v[8 * n + kind] = pop
            return v
        if j < s.Lsur:
            half = s.Ts // 2; kind = 0 if j < half else 1; t = j % half; p = perm_of(s.seed, 1, t, n)
            pa = pb = s.v0
            for k in range(n):
                a, b = pl[k], pl[n + k]
                v[kind * n + p[k]] += a - pa; v[kind * n + p[n - 1 - k]] += b - pb; pa, pb = a, b
            if kind == 0:
                for i in range(n):
                    v[7 * n + i] = v[i] * v[i]
            if t == 0:
                v[8 * n + kind] = pl[n - 1]
            return v
        assert pl[n - 1] == s.vN
        p = perm_of(s.seed, 2, j - s.Lsur, n); pr = p0 = 0
        for k in range(n):
            vk = pl[k]; a = (vk - pl[n + k]) - pr; b = (vk - pl[2 * n + k]) - p0; pr += a; p0 += b; i = p[k]
            v[2 * n + i] = a; v[3 * n + i] = b; v[4 * n + i] = a * a; v[5 * n + i] = b * b; v[6 * n + i] = a * b
        return v

    def aggregate(s, e, m):
        """mirror of CalmLedger.aggregateOf (integers, 1e18 = one utility unit)"""
        n = s.n; N = n; T = s.T; F = fact(n) if s.exact else s.Ts
        gain = (s.vN - s.v0) * Q; gC = (e[8 * n] - s.v0) * Q; gO = (e[8 * n + 1] - s.v0) * Q
        pb = [sdiv(e[i] * Q, F) for i in range(n)]; ob = [sdiv(e[n + i] * Q, F) for i in range(n)]
        sc, so = sum(pb), sum(ob)
        pb = [pb[i] - sdiv(sc, N) + sdiv(gC, N) for i in range(n)]; ob = [ob[i] - sdiv(so, N) + sdiv(gO, N) for i in range(n)]
        if T == 0:
            return [sdiv(pb[i] + sdiv(gain - gC, N), m) for i in range(n)]
        al = Q; Vf = Vo = Cc = 0
        if T >= 2:
            for i in range(n):
                r1, r2 = e[2 * n + i], e[3 * n + i]
                Vf += T * e[4 * n + i] - r1 * r1; Vo += T * e[5 * n + i] - r2 * r2; Cc += T * e[6 * n + i] - r1 * r2
            den = Vf + Vo - 2 * Cc
            if den > 0:
                al = min(max(sdiv((Vo - Cc) * Q, den), 0), Q)
        ue = [0] * n; dd = nm = 0; a = 0
        for i in range(n):
            a1 = pb[i] + sdiv(e[2 * n + i] * Q, T); a2 = ob[i] + sdiv(e[3 * n + i] * Q, T)
            ue[i] = sdiv(al * a1 + (Q - al) * a2, Q)
            to = ob[i] + sdiv(gain - gO, N); d = pb[i] + sdiv(gain - gC, N) - to
            ob[i] = to; pb[i] = d; dd += sdiv(d * d, Q); nm += sdiv((ue[i] - to) * d, Q)
        if dd > 0:
            a = min(max(sdiv(nm * Q, dd), 0), Q)
        dv = 0
        for i in range(n):
            ob[i] = ob[i] + sdiv(a * pb[i], Q); pb[i] = ue[i] - ob[i]; dv += sdiv(pb[i] * pb[i], Q)
        c = 0
        if T >= 2:
            noise = sdiv(sdiv(al * al, Q) * Vf + sdiv((Q - al) * (Q - al), Q) * Vo + sdiv(2 * al * (Q - al), Q) * Cc, T * T * (T - 1))
            if not s.exact:
                k2 = s.Ts // 2
                for i in range(n):
                    noise += sdiv((k2 * e[7 * n + i] - e[i] * e[i]) * Q, 4 * k2 * k2 * (k2 - 1))
            c = max(Q - sdiv(noise * Q, dv), 0) if dv > 0 else (Q if noise == 0 else 0)
        return [sdiv(ob[i] + sdiv(c * pb[i], Q), m) for i in range(n)]


def vbytes(v):
    return b"".join(int(x).to_bytes(8, "big", signed=True) for x in v)


class StatsTree:
    def __init__(s, ctx, payloads):
        """payloads: list of int lists for j < L"""
        s.ctx = ctx; size = 1 << ctx.D
        s.pl = [u32b(p) for p in payloads] + [b""] * (size - len(payloads))
        vecs = [ctx.leaf_vec(j, payloads[j]) if j < len(payloads) else [0] * ctx.dim for j in range(size)]
        s.levels = [[(keccak(bytes([0x10]) + j.to_bytes(32, "big") + s.pl[j]), vecs[j], None) for j in range(size)]]
        while len(s.levels[-1]) > 1:
            L = s.levels[-1]; nxt = []
            for i in range(0, len(L), 2):
                v = [a + b for a, b in zip(L[i][1], L[i + 1][1])]; vb = vbytes(v)
                nxt.append((keccak(bytes([0x11]) + L[i][0] + L[i + 1][0] + keccak(vb)), v, vb))
            s.levels.append(nxt)
        s.root = s.levels[-1][0][0]; s.rootvec = s.levels[-1][0][1]

    def path(s, level, idx):
        """level 0 = leaves; returns (idx, siblings, ancestor vec hashes)"""
        sib, vh, i = [], [], idx
        for lv in range(level, len(s.levels) - 1):
            sib.append(s.levels[lv][i ^ 1][0]); vh.append(keccak(s.levels[lv + 1][i >> 1][2])); i >>= 1
        return (idx, sib, vh)

    def node(s, level, idx):
        h, v, vb = s.levels[level][idx]
        return h, v, vb

    def child(s, level, idx):
        """Child struct of node (level, idx): leaves carry their payload"""
        if level == 0:
            return (b"\x00" * 32, b"\x00" * 32, s.pl[idx])
        L = s.levels[level - 1]
        return (L[2 * idx][0], L[2 * idx + 1][0], s.levels[level][idx][2])


def fixed_point(x, gain_units):
    """largest remainder: integers (1e-6) within one unit of x (1e18 scale) that sum to gain_units"""
    xs = np.array([xi / 1e12 for xi in x], dtype=np.float64); f = np.floor(xs).astype(np.int64)
    rem = gain_units - int(f.sum()); assert 0 <= rem <= len(f), rem
    f[np.argsort(-(xs - f))[:rem]] += 1
    return [int(v) for v in f]


class Chain:
    def __init__(s, n):
        backend = PyEVMBackend.from_mnemonic("test test test test test test test test test test test junk", num_accounts=n + 2)
        s.t = EthereumTester(backend); s.acc = s.t.get_accounts(); s.server = s.acc[0]; s.chal = s.acc[n + 1]; s.n = n
        s.clients = [to_checksum_address(a) for a in s.acc[1:n + 1]]; s.W = 5
        h = s.t.send_transaction({"from": s.server, "data": "0x" + art["bin"] + encode(["address[]", "uint256"], [s.clients, s.W]).hex(),
                                  "gas": 15_000_000, "value": 10**18, "max_fee_per_gas": 10**10, "max_priority_fee_per_gas": 10**9})
        s.C = s.t.get_transaction_receipt(h)["contract_address"]

    @staticmethod
    def call(fn, ty, a):
        return "0x" + (sel(fn) + encode(ty, a)).hex()

    def tx(s, data, frm=None):
        h = s.t.send_transaction({"from": frm or s.server, "to": s.C, "data": data, "gas": 29_000_000,
                                  "max_fee_per_gas": 10**10, "max_priority_fee_per_gas": 10**9})
        r = s.t.get_transaction_receipt(h); assert r["status"] == 1, r; return r["gas_used"]

    def reverts(s, data):
        try:
            s.tx(data, s.chal); return False
        except (TransactionFailed, AssertionError):
            return True

    def view(s, fn, ty, a, out):
        res = s.t.call({"from": s.server, "to": s.C, "data": s.call(fn, ty, a)})
        return decode(out, bytes.fromhex(res[2:]) if isinstance(res, str) else res)

    def open_round(s, r, rowsroot, whash, K):
        """commit + client nonces; returns the seed"""
        s.tx(s.call("commitRound(uint256,bytes32,bytes32,uint64,uint64)", ["uint256", "bytes32", "bytes32", "uint64", "uint64"], [r, rowsroot, whash, s.n, K]))
        nonces = [keccak(b"r%d nonce%d" % (r, i)) for i in range(s.n)]
        for i in range(s.n):
            s.tx(s.call("commitNonce(uint256,bytes32)", ["uint256", "bytes32"], [r, keccak(nonces[i])]), s.acc[1 + i])
        for i in range(s.n):
            s.tx(s.call("revealNonce(uint256,bytes32)", ["uint256", "bytes32"], [r, nonces[i]]), s.acc[1 + i])
        seed = b"\x00" * 32
        for nc in nonces:
            seed = keccak(seed + nc)
        return seed

    def post(s, r, vals, gain, troot, sroot, P):
        return s.tx(s.call(POST_SIG, POST_TY, [r, vals, gain, troot, sroot, P]))

    # challenge calldata
    def agg(s, r, tree, vals, vec=None):
        hl, hr = tree.levels[-2][0][0], tree.levels[-2][1][0]
        vb = vbytes(vec) if vec is not None else tree.levels[-1][0][2]
        return s.call("challengeAggregate(uint256,bytes32,bytes32,bytes,int256[])", ["uint256", "bytes32", "bytes32", "bytes", "int256[]"], [r, hl, hr, vb, vals])

    def node(s, r, tree, level, idx):
        return s.call("challengeNode(uint256,%s,bytes,(bytes32,bytes32,bytes),(bytes32,bytes32,bytes))" % PATH_T,
                      ["uint256", PATH_T, "bytes", "(bytes32,bytes32,bytes)", "(bytes32,bytes32,bytes)"],
                      [r, tree.path(level, idx), tree.levels[level][idx][2], tree.child(level - 1, 2 * idx), tree.child(level - 1, 2 * idx + 1)])

    def shape(s, r, tree, j):
        return s.call("challengeLeafShape(uint256,%s,bytes)" % PATH_T, ["uint256", PATH_T, "bytes"], [r, tree.path(0, j), tree.pl[j]])

    def pop(s, r, tree, j, which, k, bm, ptrace):
        return s.call("challengeLeafPop(uint256,%s,bytes,uint256,uint256,bytes,bytes32[])" % PATH_T,
                      ["uint256", PATH_T, "bytes", "uint256", "uint256", "bytes", "bytes32[]"], [r, tree.path(0, j), tree.pl[j], which, k, bm, ptrace])

    def budget(s, r):
        return s.call("challengeBudget(uint256)", ["uint256"], [r])

    def finalize(s, r, vals):
        s.t.mine_blocks(s.W + 1)
        return s.call("finalize(uint256,address[],int256[])", ["uint256", "address[]", "int256[]"], [r, s.clients, vals])


def int_predict(q, g, w, S, oa=False):
    WS = int(w[S].sum()); lin = np.einsum("i,imk->mk", w[S], q[S])
    if oa:
        return np.argmax(lin, axis=1)
    cur = np.einsum("i,imk->mk", w[S] * (WS - w[S]), g[S])
    return np.argmax(2 * WS * lin - cur, axis=1)


def bm_of(corr):
    return np.packbits(corr.astype(np.uint8), bitorder="little").tobytes()


def popc(bm):
    return int(np.unpackbits(np.frombuffer(bm, dtype=np.uint8)).sum())


def real_n10():
    from flv import cv2
    f = sorted(glob.glob(os.path.join(ROOT, "results", "r3dev", "lgK_fmnist_mixed_s100_*.npz")))[0]
    d = np.load(f); L = torch.as_tensor(d["lg"][2]); y = d["y"]; w0 = d["w"]; n = len(w0); full = (1 << n) - 1; B = 5 * n
    yt = torch.as_tensor(y)

    class TabGame:   # as in code/r4/bench_r4.py
        def __init__(s):
            s.L = L; s.y = yt; s.w = w0; s.utility = "acc"; s.n = n; s.full = full
            s.vt = cv2.U(L, yt, "acc").double().numpy(); s.cache = set(); s.z0 = L[0]; s.Z = L[[1 << i for i in range(n)]]
        def logits(s, m): s.cache.add(m); return s.L[m]
        def v(s, m): s.cache.add(m); return float(s.vt[m])
        @property
        def count(s): return len(s.cache)

    G0 = TabGame()
    gfit = cv2.fit_curvature(G0, [full ^ (1 << i) for i in range(n)] + [full]).numpy()
    q = np.round(G0.Z.numpy() * SCALE).astype(np.int64); gq = np.round(gfit * SCALE).astype(np.int64); w = np.round(w0).astype(np.int64)
    cnt = np.round(G0.vt * N_VAL).astype(np.int64); assert np.allclose(cnt / N_VAL, G0.vt)
    v0, vN = int(cnt[0]), int(cnt[full])
    sbm = {(kd, mk): bm_of(int_predict(q, gq, w, [i for i in range(n) if (mk >> i) & 1], kd == 1) == y) for kd in (0, 1) for mk in range(1, 1 << n)}
    # float surrogate bits for comparison
    def fl(mk, kd):
        S = [i for i in range(n) if (mk >> i) & 1]; a = w0[S] / w0[S].sum()
        z = np.einsum("i,imk->mk", a, G0.Z.numpy()[S])
        if kd == 0:
            z = z - 0.5 * np.einsum("i,imk->mk", a * (1 - a), gfit[S])
        return np.argmax(z, 1) == y
    agree_oa = float(np.mean([np.mean(np.unpackbits(np.frombuffer(sbm[(1, mk)], np.uint8), bitorder="little")[:N_VAL].astype(bool) == fl(mk, 1)) for mk in range(1, 1 << n)]))
    pops = {k: popc(b) for k, b in sbm.items()}
    rows = [b"".join(int(x).to_bytes(4, "big", signed=True) for x in np.concatenate([q[:, m, :].ravel(), gq[:, m, :].ravel()])) for m in range(N_VAL)]
    RL = merkle([keccak(m.to_bytes(32, "big") + bytes([int(y[m])]) + rows[m]) for m in range(N_VAL)])
    LOOq = np.round(np.stack([L[full ^ (1 << k)].numpy() for k in range(n)] + [L[full].numpy()]) * SCALE).astype(np.int64)   # (n+1, m, K)
    loos = [b"".join(int(x).to_bytes(4, "big", signed=True) for x in LOOq[:, m_, :].ravel()) for m_ in range(N_VAL)]
    lleaves = [keccak(bytes([3]) + m_.to_bytes(32, "big") + loos[m_]) for m_ in range(N_VAL)]
    whash = keccak(b"".join(int(x).to_bytes(32, "big") for x in w))
    ch = Chain(n); out = {"n": n, "mode": "exact", "B": B, "source": os.path.basename(f) + " round idx 2"}

    def build(seed, T_claim=None, tamper=None):
        T = budget_T(seed, n, B) if T_claim is None else T_claim
        ctx = Ctx(n, seed, T, 0, v0, vN); h = (1 << n) - 1
        pl = [[pops[(0, mk)]] for mk in range(1, h + 1)] + [[pops[(1, mk)]] for mk in range(1, h + 1)]
        perms = []
        for t in range(T):
            p = perm_of(seed, 2, t, n); perms.append(p); pref = []; mk = 0
            for k in range(n):
                mk |= 1 << p[k]; pref.append(mk)
            pl.append([int(cnt[x]) for x in pref] + [pops[(0, x)] for x in pref] + [pops[(1, x)] for x in pref])
        if tamper:
            tamper(pl)
        pleaves = [keccak(bytes([0, 2]) + t.to_bytes(32, "big") + b"".join(x.to_bytes(32, "big") for x in p)) for t, p in enumerate(perms)]
        sleaves = [keccak(bytes([2, kd]) + mk.to_bytes(32, "big") + sbm[(kd, mk)]) for kd in (0, 1) for mk in range(1, h + 1)]
        TL = merkle(pleaves + sleaves + lleaves)
        tree = StatsTree(ctx, pl)
        return ctx, tree, TL, len(pleaves)

    def sproof(TL, npl, kd, mk):
        return mproof(TL, npl + kd * ((1 << n) - 1) + mk - 1)

    gainU = (vN - v0) * 10**6 // N_VAL
    def P(ctx):
        return (ctx.T, 0, N_VAL, B, v0, vN)

    # ---- round 1: honest
    seed = ch.open_round(1, RL[-1][0], whash, K)
    ctx, tree, TL, npl = build(seed)
    x = ctx.aggregate(tree.rootvec, N_VAL); vals = fixed_point(x, gainU)
    out["post_estimate"] = ch.post(1, vals, gainU, TL[-1][0], tree.root, P(ctx))
    onchain = ch.view("aggregateOf(uint256,bytes)", ["uint256", "bytes"], [1, vbytes(tree.rootvec)], ["int256[]"])[0]
    out["mirror_equals_onchain"] = list(onchain) == list(x)
    out["onchain_budgetT"] = ch.view("budgetT(uint256)", ["uint256"], [1], ["uint256"])[0]
    # float CALM of the experiments with the same residual permutations
    class SeedRng:
        def __init__(s): s.t = 0
        def permutation(s, n_):
            p = np.array(perm_of(seed, 2, s.t, n_)); s.t += 1; return p
    G1 = TabGame(); est, info = cv2.calm(G1, B, SeedRng(), select=True, combo=True, design="loo", return_info=True)
    out["T"] = ctx.T; out["T_cv2"] = info["T"]; out["L"] = ctx.L; out["depth"] = ctx.D
    out["max_abs_diff_vs_float_calm"] = float(np.max(np.abs(np.array(x) / 1e18 - est)))
    out["rel_diff_vs_float_calm"] = float(np.linalg.norm(np.array(x) / 1e18 - est) / np.linalg.norm(est))
    out["max_abs_diff_posted_vs_float"] = float(np.max(np.abs(np.array(vals) / 1e6 - est)))
    out["int_float_agreement_oa_sets"] = agree_oa
    h = (1 << n) - 1; jres = ctx.Lsur + 1; mk5 = 0b0101010101
    hon = {
        "aggregate": ch.reverts(ch.agg(1, tree, vals)),
        "node_root": ch.reverts(ch.node(1, tree, ctx.D, 0)),
        "node_leafparent_sets": ch.reverts(ch.node(1, tree, 1, (mk5 - 1) // 2)),
        "node_leafparent_res": ch.reverts(ch.node(1, tree, 1, jres // 2)),
        "shape_set": ch.reverts(ch.shape(1, tree, mk5 - 1)),
        "shape_res": ch.reverts(ch.shape(1, tree, jres)),
        "shape_empty": ch.reverts(ch.shape(1, tree, ctx.L)) if ctx.L < (1 << ctx.D) else True,
        "pop_set_calm": ch.reverts(ch.pop(1, tree, mk5 - 1, 0, 0, sbm[(0, mk5)], sproof(TL, npl, 0, mk5))),
        "pop_set_oa": ch.reverts(ch.pop(1, tree, h + mk5 - 1, 0, 0, sbm[(1, mk5)], sproof(TL, npl, 1, mk5))),
        "budget": ch.reverts(ch.budget(1)),
    }
    p1 = perm_of(seed, 2, 1, n); mk = sum(1 << p1[i] for i in range(4))
    hon["pop_res_calm"] = ch.reverts(ch.pop(1, tree, jres, 0, 3, sbm[(0, mk)], sproof(TL, npl, 0, mk)))
    hon["pop_res_oa"] = ch.reverts(ch.pop(1, tree, jres, 1, 3, sbm[(1, mk)], sproof(TL, npl, 1, mk)))
    fit = lambda rr, j_, c_, row_, TL_: ch.call("challengeFit(uint256,uint256,uint256,uint8,bytes,bytes32[],bytes,bytes32[],uint256[])",
                    ["uint256", "uint256", "uint256", "uint8", "bytes", "bytes32[]", "bytes", "bytes32[]", "uint256[]"],
                    [rr, j_, c_, int(y[j_]), row_, mproof(RLx[0], j_), loos[j_], mproof(TL_, npl + 2 * h + j_), [int(x) for x in w]])
    RLx = [RL]
    hon["fit"] = all(ch.reverts(fit(1, j_, c_, rows[j_], TL)) for j_, c_ in ((17, int(y[17])), (17, (int(y[17]) + 3) % K), (523, 0), (999, 9)))
    chk = [(j_, c_) for j_ in range(0, N_VAL, 10) for c_ in range(K)]
    out["fit_honest_coords_checked"] = len(chk)
    out["fit_honest_violations"] = int(sum(ch.view("fitViolated(uint256,uint256,uint256,bytes,bytes,uint256[])", ["uint256", "uint256", "uint256", "bytes", "bytes", "uint256[]"],
                                                   [n, K, c_, rows[j_], loos[j_], [int(x) for x in w]], ["bool"])[0] for j_, c_ in chk))
    out["honest_reverts"] = hon
    out["finalize"] = ch.tx(ch.finalize(1, vals))
    g = {}
    # ---- round 2: balanced but wrong values, correct trace and statistics
    seed = ch.open_round(2, RL[-1][0], whash, K); ctx, tree, TL, npl = build(seed)
    x = ctx.aggregate(tree.rootvec, N_VAL); good = fixed_point(x, gainU); bad = list(good); bad[0] += 2000; bad[1] -= 2000
    ch.post(2, bad, gainU, TL[-1][0], tree.root, P(ctx)); g["aggregate"] = ch.tx(ch.agg(2, tree, bad), ch.chal)
    if fitonly:
        out["fraud_gas"] = g; out["stats_bytes"] = stats_bytes(tree, ctx); out["bitmap_bytes_total"] = int(len(cells) * nb)
        return out
    # ---- round 3: one CALM correct-count raised by 40 in a leaf, statistics and values consistent with it
    seed = ch.open_round(3, RL[-1][0], whash, K)
    def t3(pl): pl[mk5 - 1][0] += 40
    ctx, tree, TL, npl = build(seed, tamper=t3); x = ctx.aggregate(tree.rootvec, N_VAL); vals3 = fixed_point(x, gainU)
    ch.post(3, vals3, gainU, TL[-1][0], tree.root, P(ctx))
    out["tampered_leaf_passes_aggregate_and_node"] = ch.reverts(ch.agg(3, tree, vals3)) and ch.reverts(ch.node(3, tree, 1, (mk5 - 1) // 2))
    out["tampered_leaf_value_shift"] = float(np.max(np.abs(np.array(vals3) - np.array(fixed_point(Ctx(n, seed, ctx.T, 0, v0, vN).aggregate(build(seed)[1].rootvec, N_VAL), gainU)))) / 1e6)
    g["leaf_pop"] = ch.tx(ch.pop(3, tree, mk5 - 1, 0, 0, sbm[(0, mk5)], sproof(TL, npl, 0, mk5)), ch.chal)
    # ---- round 4: the root vector moves 1 % of client 0's surrogate sum to client 1 without changing the children
    seed = ch.open_round(4, RL[-1][0], whash, K); ctx, tree, TL, npl = build(seed)
    v = list(tree.rootvec); dlt = abs(v[0]) // 100 + 1; v[0] += dlt; v[1] -= dlt; vb = vbytes(v)
    top = tree.levels[-1]; hl, hr = tree.levels[-2][0][0], tree.levels[-2][1][0]
    top[0] = (keccak(bytes([0x11]) + hl + hr + keccak(vb)), v, vb); tree.root = top[0][0]; tree.rootvec = v
    vals4 = fixed_point(ctx.aggregate(v, N_VAL), gainU)
    ch.post(4, vals4, gainU, TL[-1][0], tree.root, P(ctx))
    g["node_root"] = ch.tx(ch.node(4, tree, ctx.D, 0), ch.chal)
    # ---- round 5: one residual permutation dropped (T - 1), statistics and values consistent
    seed = ch.open_round(5, RL[-1][0], whash, K); T5 = budget_T(seed, n, B) - 1
    ctx, tree, TL, npl = build(seed, T_claim=T5); vals5 = fixed_point(ctx.aggregate(tree.rootvec, N_VAL), gainU)
    ch.post(5, vals5, gainU, TL[-1][0], tree.root, P(ctx)); g["budget"] = ch.tx(ch.budget(5), ch.chal)
    # ---- round 6: a residual permutation that does not end at vN
    seed = ch.open_round(6, RL[-1][0], whash, K)
    ctx, tree, TL, npl = build(seed)
    tree.pl[ctx.Lsur] = tree.pl[ctx.Lsur][:4 * (n - 1)] + (vN + 3).to_bytes(4, "big") + tree.pl[ctx.Lsur][4 * n:]
    L0 = tree.levels[0]; L0[ctx.Lsur] = (keccak(bytes([0x10]) + ctx.Lsur.to_bytes(32, "big") + tree.pl[ctx.Lsur]), L0[ctx.Lsur][1], None)
    for lv in range(1, len(tree.levels)):      # rehash the path (vectors unchanged)
        i = ctx.Lsur >> lv; A = tree.levels[lv - 1]; hh, vv, vb = tree.levels[lv][i]
        tree.levels[lv][i] = (keccak(bytes([0x11]) + A[2 * i][0] + A[2 * i + 1][0] + keccak(vb)), vv, vb)
    tree.root = tree.levels[-1][0][0]
    vals6 = fixed_point(ctx.aggregate(tree.rootvec, N_VAL), gainU)
    ch.post(6, vals6, gainU, TL[-1][0], tree.root, P(ctx)); g["leaf_shape"] = ch.tx(ch.shape(6, tree, ctx.Lsur), ch.chal)
    # ---- round 7: curvature of client 3 at example 17, true class, shifted by 0.2 (bits recomputed consistently)
    gq2 = gq.copy(); gq2[3, 17, int(y[17])] += int(0.2 * SCALE)
    rows2 = list(rows); rows2[17] = b"".join(int(x).to_bytes(4, "big", signed=True) for x in np.concatenate([q[:, 17, :].ravel(), gq2[:, 17, :].ravel()]))
    RL2 = merkle([keccak(m_.to_bytes(32, "big") + bytes([int(y[m_])]) + rows2[m_]) for m_ in range(N_VAL)]); RLx[0] = RL2
    seed = ch.open_round(7, RL2[-1][0], whash, K); ctx, tree, TL, npl = build(seed)
    vals7 = fixed_point(ctx.aggregate(tree.rootvec, N_VAL), gainU)
    ch.post(7, vals7, gainU, TL[-1][0], tree.root, P(ctx)); g["fit"] = ch.tx(fit(7, 17, int(y[17]), rows2[17], TL), ch.chal)
    gmax = np.abs(gq).max(); out["fit_tolerance_note"] = "g quantised to 1/%d; |g| max %d units" % (SCALE, int(gmax))
    out["fraud_gas"] = g
    out["voided_round_cannot_finalize"] = ch.reverts(ch.finalize(2, bad))
    # data published for the dispute in exact mode: OA bit maps and the statistics tree (payloads + int64 vectors of
    # the internal nodes that are not over empty leaves)
    out["oa_bitmap_bytes"] = int(sum(len(sbm[(1, mk)]) for mk in range(1, 1 << n)))
    out["stats_bytes"] = stats_bytes(tree, ctx)
    return out


def stats_bytes(tree, ctx):
    pl = sum(len(p) for p in tree.pl); inner = 0
    for lv in range(1, len(tree.levels)):
        live = (ctx.L + (1 << lv) - 1) >> lv
        inner += live * (32 + 8 * ctx.dim)
    return int(pl + inner)


def synthetic(n, fitonly=False):
    # fitonly: settlement of the curvature proxy alone (B = 2n + 2, hence T = 0 residual permutations)
    rng = np.random.default_rng(n); B = 2 * n + 2 if fitonly else 5 * n; nb = N_VAL // 8
    ch = Chain(n); out = {"n": n, "mode": "sampled" + ("-fitonly" if fitonly else ""), "B": B, "Ts": TS, "source": "synthetic bit maps and utilities (gas only)"}
    v0, vN = 480, 490; gainU = (vN - v0) * 10**6 // N_VAL
    w = [int(x) for x in rng.integers(150, 900, n)]; whash = keccak(b"".join(x.to_bytes(32, "big") for x in w))
    rowsb = [rng.integers(-3000, 3000, 2 * n * K).astype(">i4").tobytes() for _ in range(N_VAL)]; ys = rng.integers(0, K, N_VAL)
    RL = merkle([keccak(m_.to_bytes(32, "big") + bytes([int(ys[m_])]) + rowsb[m_]) for m_ in range(N_VAL)]); rowsroot = RL[-1][0]
    loos = [rng.integers(-3000, 3000, (n + 1) * K).astype(">i4").tobytes() for _ in range(N_VAL)]
    lleaves = [keccak(bytes([3]) + m_.to_bytes(32, "big") + loos[m_]) for m_ in range(N_VAL)]
    half = TS // 2

    def build(seed, T=None, tamper=None):
        T = budget_T(seed, n, B) if T is None else T
        ctx = Ctx(n, seed, T, TS, v0, vN)
        R = np.random.default_rng(int.from_bytes(seed[:4], "big"))
        perms = [perm_of(seed, 2, t, n) for t in range(T)]
        pleaves = [keccak(bytes([0, 2]) + t.to_bytes(32, "big") + b"".join(x.to_bytes(32, "big") for x in p)) for t, p in enumerate(perms)]
        cells = {}; cl = []
        fullbm = [R.integers(0, 256, nb, dtype=np.uint8) for _ in range(2)]     # the bit map of N is the same in every permutation
        for kd in (0, 1):
            for t in range(half):
                for pt in (1, 3):
                    raw = R.integers(0, 256, (n, nb), dtype=np.uint8); raw[n - 1] = fullbm[kd]
                    for k in range(n):
                        bm = raw[k].tobytes(); cells[(pt, kd, t, k)] = bm
                        cl.append(keccak(bytes([1, pt, kd]) + t.to_bytes(32, "big") + k.to_bytes(32, "big") + bm))
            for t in range(T):
                raw = R.integers(0, 256, (n, nb), dtype=np.uint8); raw[n - 1] = fullbm[kd]
                for k in range(n):
                    bm = raw[k].tobytes(); cells[(2, kd, t, k)] = bm
                    cl.append(keccak(bytes([1, 2, kd]) + t.to_bytes(32, "big") + k.to_bytes(32, "big") + bm))
        index = {key: len(pleaves) + i for i, key in enumerate(cells)}
        TL = merkle(pleaves + cl + lleaves); index["loo"] = len(pleaves) + len(cl)
        pc = {key: popc(b) for key, b in cells.items()}
        pl = []
        for kd in (0, 1):
            for t in range(half):
                pl.append([pc[(1, kd, t, k)] for k in range(n)] + [pc[(3, kd, t, k)] for k in range(n)])
        for t in range(T):
            vv = [int(x) for x in R.integers(300, 700, n)]; vv[-1] = vN
            pl.append(vv + [pc[(2, 0, t, k)] for k in range(n)] + [pc[(2, 1, t, k)] for k in range(n)])
        if tamper:
            tamper(pl)
        return ctx, StatsTree(ctx, pl), TL, cells, index

    def P(ctx):
        return (ctx.T, TS, N_VAL, B, v0, vN)
    g = {}
    # round 1: honest
    seed = ch.open_round(1, rowsroot, whash, K); ctx, tree, TL, cells, index = build(seed)
    x = ctx.aggregate(tree.rootvec, N_VAL); vals = fixed_point(x, gainU)
    out["post_estimate"] = ch.post(1, vals, gainU, TL[-1][0], tree.root, P(ctx))
    onchain = ch.view("aggregateOf(uint256,bytes)", ["uint256", "bytes"], [1, vbytes(tree.rootvec)], ["int256[]"])[0]
    out["mirror_equals_onchain"] = list(onchain) == list(x)
    out["T"] = ctx.T; out["L"] = ctx.L; out["depth"] = ctx.D; out["trace_leaves"] = len(TL[0]); out["trace_depth"] = len(TL) - 1
    j0 = 5; key = (1, 0, j0, 7)
    out["honest_reverts"] = {"aggregate": ch.reverts(ch.agg(1, tree, vals)), "node_root": ch.reverts(ch.node(1, tree, ctx.D, 0)),
                             "pop_pair": ch.reverts(ch.pop(1, tree, j0, 0, 7, cells[key], mproof(TL, index[key]))),
                             "budget": ch.reverts(ch.budget(1))}
    out["finalize"] = ch.tx(ch.finalize(1, vals))
    # round 2: wrong values
    seed = ch.open_round(2, rowsroot, whash, K); ctx, tree, TL, cells, index = build(seed)
    good = fixed_point(ctx.aggregate(tree.rootvec, N_VAL), gainU); bad = list(good); bad[0] += 2000; bad[1] -= 2000
    ch.post(2, bad, gainU, TL[-1][0], tree.root, P(ctx)); g["aggregate"] = ch.tx(ch.agg(2, tree, bad), ch.chal)
    if fitonly:
        out["fraud_gas"] = g; out["stats_bytes"] = stats_bytes(tree, ctx); out["bitmap_bytes_total"] = int(len(cells) * nb)
        return out
    # round 3: falsified count in a pair leaf (member B, position 7)
    seed = ch.open_round(3, rowsroot, whash, K)
    def t3(pl): pl[j0][n + 7] += 40
    ctx, tree, TL, cells, index = build(seed, tamper=t3); vals3 = fixed_point(ctx.aggregate(tree.rootvec, N_VAL), gainU)
    ch.post(3, vals3, gainU, TL[-1][0], tree.root, P(ctx)); key = (3, 0, j0, 7)
    g["leaf_pop_pair"] = ch.tx(ch.pop(3, tree, j0, 1, 7, cells[key], mproof(TL, index[key])), ch.chal)
    # round 4: inconsistent root node
    seed = ch.open_round(4, rowsroot, whash, K); ctx, tree, TL, cells, index = build(seed)
    v = list(tree.rootvec); v[0] += 50; v[1] -= 50; vb = vbytes(v); hl, hr = tree.levels[-2][0][0], tree.levels[-2][1][0]
    tree.levels[-1][0] = (keccak(bytes([0x11]) + hl + hr + keccak(vb)), v, vb); tree.root = tree.levels[-1][0][0]; tree.rootvec = v
    vals4 = fixed_point(ctx.aggregate(v, N_VAL), gainU)
    ch.post(4, vals4, gainU, TL[-1][0], tree.root, P(ctx)); g["node_root"] = ch.tx(ch.node(4, tree, ctx.D, 0), ch.chal)
    # round 5: inconsistent node just above the leaves (pair leaves 4, 5)
    seed = ch.open_round(5, rowsroot, whash, K); ctx, tree, TL, cells, index = build(seed)
    lv = 1; i = 2; hh, vv, vb = tree.levels[lv][i]; vv = list(vv); vv[3] += 9; vb = vbytes(vv)
    tree.levels[lv][i] = (keccak(bytes([0x11]) + tree.levels[0][4][0] + tree.levels[0][5][0] + keccak(vb)), vv, vb)
    for l2 in range(lv + 1, len(tree.levels)):
        ii = i >> (l2 - lv); A = tree.levels[l2 - 1]; _, v2, _ = tree.levels[l2][ii]
        v2 = [a + b for a, b in zip(A[2 * ii][1], A[2 * ii + 1][1])]; b2 = vbytes(v2)
        tree.levels[l2][ii] = (keccak(bytes([0x11]) + A[2 * ii][0] + A[2 * ii + 1][0] + keccak(b2)), v2, b2)
    tree.root = tree.levels[-1][0][0]; tree.rootvec = tree.levels[-1][0][1]
    vals5 = fixed_point(ctx.aggregate(tree.rootvec, N_VAL), gainU)
    ch.post(5, vals5, gainU, TL[-1][0], tree.root, P(ctx)); g["node_leafparent"] = ch.tx(ch.node(5, tree, 1, 2), ch.chal)
    # round 6: residual permutation count
    seed = ch.open_round(6, rowsroot, whash, K); T6 = budget_T(seed, n, B) + 1
    ctx, tree, TL, cells, index = build(seed, T=T6); vals6 = fixed_point(ctx.aggregate(tree.rootvec, N_VAL), gainU)
    ch.post(6, vals6, gainU, TL[-1][0], tree.root, P(ctx)); g["budget"] = ch.tx(ch.budget(6), ch.chal)
    # round 7: curvature fit (random rows violate the normal equations; gas depends only on sizes)
    seed = ch.open_round(7, rowsroot, whash, K); ctx, tree, TL, cells, index = build(seed)
    vals7 = fixed_point(ctx.aggregate(tree.rootvec, N_VAL), gainU); ch.post(7, vals7, gainU, TL[-1][0], tree.root, P(ctx))
    g["fit"] = ch.tx(ch.call("challengeFit(uint256,uint256,uint256,uint8,bytes,bytes32[],bytes,bytes32[],uint256[])",
                    ["uint256", "uint256", "uint256", "uint8", "bytes", "bytes32[]", "bytes", "bytes32[]", "uint256[]"],
                    [7, 5, 2, int(ys[5]), rowsb[5], mproof(RL, 5), loos[5], mproof(TL, index["loo"] + 5), w]), ch.chal)
    out["fraud_gas"] = g
    out["stats_bytes"] = stats_bytes(tree, ctx)
    out["bitmap_bytes_total"] = int(len(cells) * nb)
    return out


if __name__ == "__main__":
    res = {"solc": "0.8.24 (via-ir, runs=200)", "runtime_bytes": len(art["bin-runtime"]) // 2, "N_val": N_VAL, "runs": []}
    which = sys.argv[1:] or ["10", "50", "100"]
    if which == ["fitonly"]:      # separate output file; the main runs are unchanged
        res["runs"] = [synthetic(n_, fitonly=True) for n_ in (50, 100)]
        json.dump(res, open(os.path.join(ROOT, "results", "chain", "gas_fitonly.json"), "w"), indent=1)
        print(json.dumps(res["runs"])); sys.exit(0)
    for w_ in which:
        r_ = real_n10() if w_ == "10" else synthetic(int(w_))
        print(json.dumps(r_), flush=True); res["runs"].append(r_)
    if not sys.argv[1:]:
        json.dump(res, open(os.path.join(ROOT, "results", "chain", "gas_dispute.json"), "w"), indent=1)
        print("wrote results/chain/gas_dispute.json")
