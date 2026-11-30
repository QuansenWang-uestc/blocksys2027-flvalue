"""Trace challenges of CalmLedger (commit -> client commit-reveal seed -> budget-balanced post -> challenge window -> finalize).
n = 10: real FMNIST dev round (coalition-logit table), curvature fitted on leave-one-out logits, honest trace computed
in integer arithmetic; honest challenges must revert, tampered ones must void the round. Also reports how often the
integer (on-chain) and float (experiment) surrogate predictions agree.
n = 50 / 100: gas only, synthetic rows of the real size (gas depends on sizes, not values); realistic tree depths.
Exact mode (n <= 12, rounds 4-5 of the n = 10 run): the trace holds the residual permutations and the bit maps of all
2^n - 1 non-empty coalitions; an honest challengeSet must revert and a flipped bit must void the round.
Writes results/chain/gas_calm.json."""
import json, os, sys, glob, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("SOLCX_BINARY_PATH", os.path.join(os.path.dirname(HERE), ".solcx"))
import solcx
from eth_tester import EthereumTester, PyEVMBackend
from eth_tester.exceptions import TransactionFailed
from eth_abi import encode
from eth_utils import function_signature_to_4byte_selector as sel, keccak, to_checksum_address
# helpers copied verbatim from gas_real.py (importing it would execute its measurement)
def fixed_point(phi, gain, scale=10**6):
    """Largest-remainder rounding: integers that sum exactly to round(gain*scale). Valid only if sum(phi) == gain
    up to < 1 unit; returns None otherwise (the estimate cannot be settled without renormalisation)."""
    x = np.asarray(phi, dtype=np.float64) * scale; target = int(round(gain * scale)); f = np.floor(x).astype(np.int64)
    rem = target - int(f.sum())
    if rem < 0 or rem > len(f):
        return None, target
    f[np.argsort(-(x - f))[:rem]] += 1
    assert int(f.sum()) == target
    return [int(v) for v in f], target


def merkle(leaves):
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


def proof(layers, idx):
    pr = []
    for L in layers[:-1]:
        if (idx ^ 1) < len(L):
            pr.append(L[idx ^ 1])
        idx //= 2
    return pr



art = solcx.compile_source(open(os.path.join(HERE, "CalmLedger.sol")).read(), output_values=["abi", "bin"], solc_version="0.8.24",
                           optimize=True, optimize_runs=200, via_ir=True)["<stdin>:CalmLedger"]
SCALE = 1000         # logits and curvatures quantised to 0.001
POST_SIG = "postEstimate(uint256,int256[],int256,bytes32,bytes32,(uint32,uint32,uint32,uint32,uint32,uint32))"
POST_TY = ["uint256", "int256[]", "int256", "bytes32", "bytes32", "(uint32,uint32,uint32,uint32,uint32,uint32)"]
ZROOT = keccak(b"statistics root not exercised here (see gas_dispute.py)")
def prm(n, G):
    """round parameters (T, Ts, m, B, v0, vN) consistent with the posted gain G (1e-6 units, m = N_VAL)"""
    d = G * N_VAL // 10**6; assert d * 10**6 == G * N_VAL
    return (T_RES, TS, N_VAL, 20 * n, 0 if d >= 0 else -d, d if d >= 0 else 0)
N_VAL = 1000; K = 10; TS = 2000; T_RES = 18


def perm_of(seed, tag, t, n):
    p = list(range(n))
    for j in range(n - 1, 0, -1):
        k = int.from_bytes(keccak(seed + bytes([tag]) + t.to_bytes(32, "big") + j.to_bytes(32, "big")), "big") % (j + 1)
        p[j], p[k] = p[k], p[j]
    return p


def int_predict(q, g, w, S):
    """q, g: (n, N, K) int64; w: int64 (n,); S: list of client ids -> (N,) predicted class (integer arithmetic)."""
    WS = int(w[S].sum())
    lin = np.einsum("i,imk->mk", w[S], q[S]); cur = np.einsum("i,imk->mk", w[S] * (WS - w[S]), g[S])
    return np.argmax(2 * WS * lin - cur, axis=1)


def float_predict(q, g, w, S):
    a = w[S] / w[S].sum()
    z = np.einsum("i,imk->mk", a, q[S] / SCALE) - 0.5 * np.einsum("i,imk->mk", a * (1 - a), g[S] / SCALE)
    return np.argmax(z, axis=1)


def row_bytes(q, g, m):
    return b"".join(int(x).to_bytes(4, "big", signed=True) for x in np.concatenate([q[:, m, :].ravel(), g[:, m, :].ravel()]))


def run(n, q, g, w, y, phi, gain, label, honest_trace):
    backend = PyEVMBackend.from_mnemonic("test test test test test test test test test test test junk", num_accounts=n + 2)
    t = EthereumTester(backend); acc = t.get_accounts(); server = acc[0]; chal = acc[n + 1]
    clients = [to_checksum_address(a) for a in acc[1:n + 1]]
    call = lambda fn, ty, a: "0x" + (sel(fn) + encode(ty, a)).hex()

    def tx(to, data, frm=server, value=0):
        h = t.send_transaction({"from": frm, "to": to, "data": data, "gas": 29_000_000, "value": value,
                                "max_fee_per_gas": 10**10, "max_priority_fee_per_gas": 10**9})
        r = t.get_transaction_receipt(h); assert r["status"] == 1, r; return r["gas_used"]

    def reverts(to, data, frm):
        try:
            tx(to, data, frm); return False
        except (TransactionFailed, AssertionError):
            return True

    WINDOW = 5
    ctor = encode(["address[]", "uint256"], [clients, WINDOW])
    h = t.send_transaction({"from": server, "data": "0x" + art["bin"] + ctor.hex(), "gas": 15_000_000, "value": 10**18,
                            "max_fee_per_gas": 10**10, "max_priority_fee_per_gas": 10**9})
    rc = t.get_transaction_receipt(h); C = rc["contract_address"]; g_deploy = rc["gas_used"]
    # 1. commitment to the output rows and weights
    rows = [row_bytes(q, g, m) for m in range(N_VAL)]
    rleaves = [keccak(m.to_bytes(32, "big") + bytes([int(y[m])]) + rows[m]) for m in range(N_VAL)]
    RL = merkle(rleaves); wlist = [int(x) for x in w]
    whash = keccak(b"".join(x.to_bytes(32, "big") for x in wlist))
    r = 1
    g_commit = tx(C, call("commitRound(uint256,bytes32,bytes32,uint64,uint64)", ["uint256", "bytes32", "bytes32", "uint64", "uint64"],
                          [r, RL[-1][0], whash, n, K]))
    # 2. client commit-reveal
    nonces = [keccak(b"nonce%d" % i) for i in range(n)]
    g_nc = [tx(C, call("commitNonce(uint256,bytes32)", ["uint256", "bytes32"], [r, keccak(nonces[i])]), frm=acc[1 + i]) for i in range(n)]
    g_nr = [tx(C, call("revealNonce(uint256,bytes32)", ["uint256", "bytes32"], [r, nonces[i]]), frm=acc[1 + i]) for i in range(n)]
    seed = b"\x00" * 32
    for nc in nonces:
        seed = keccak(seed + nc)
    # 3. trace: residual permutations (tag 2) and surrogate cells (tag 1)
    perms_res = [perm_of(seed, 2, tt, n) for tt in range(T_RES)]
    pleaves = [keccak(bytes([0, 2]) + tt.to_bytes(32, "big") + b"".join(x.to_bytes(32, "big") for x in p)) for tt, p in enumerate(perms_res)]
    nb = (N_VAL + 7) // 8; cells = {}; cleaves = []
    rng = np.random.default_rng(0); chal_t, chal_k = 7, n // 2
    for tt in range(TS):
        p = perm_of(seed, 1, tt, n) if (honest_trace or tt == chal_t) else None
        for k in range(n):
            if honest_trace or (tt == chal_t and k == chal_k):
                corr = int_predict(q, g, w, p[:k + 1]) == y
                bm = np.packbits(corr.astype(np.uint8), bitorder="little").tobytes()
            else:
                bm = rng.integers(0, 256, nb, dtype=np.uint8).tobytes()
            cells[(tt, k)] = bm; cleaves.append(keccak(bytes([1, 1, 0]) + tt.to_bytes(32, "big") + k.to_bytes(32, "big") + bm))
    TL = merkle(pleaves + cleaves); troot = TL[-1][0]
    vals, G = fixed_point(phi, gain); assert vals is not None
    g_post = tx(C, call(POST_SIG, POST_TY, [r, vals, G, troot, ZROOT, prm(n, G)]))
    # 4a. permutation challenge: honest leaf must revert; tampered leaf (swap two entries) proves fraud on a fresh copy
    pt = 3; good = perms_res[pt]
    honest_perm_reverts = reverts(C, call("challengePerm(uint256,uint8,uint256,uint16[],bytes32[])", ["uint256", "uint8", "uint256", "uint16[]", "bytes32[]"],
                                          [r, 2, pt, good, proof(TL, pt)]), chal)
    # 4b. cell challenge (honest) must revert
    m = 17; cl = (chal_t, chal_k); idx = len(pleaves) + chal_t * n + chal_k
    cell_args = lambda rr, bm, tree: call("challengeCell(uint256,(uint8,uint8,uint256,uint256,uint256,uint8),bytes,bytes32[],bytes,bytes32[],uint256[])",
                                ["uint256", "(uint8,uint8,uint256,uint256,uint256,uint8)", "bytes", "bytes32[]", "bytes", "bytes32[]", "uint256[]"],
                                [rr, (1, 0, chal_t, chal_k, m, int(y[m])), bm, proof(tree, idx), rows[m], proof(RL, m), wlist])
    honest_cell_reverts = reverts(C, cell_args(r, cells[cl], TL), chal)
    g_finalize = None
    # finalize after the window (honest path)
    t.mine_blocks(WINDOW + 1)
    g_finalize = tx(C, call("finalize(uint256,address[],int256[])", ["uint256", "address[]", "int256[]"], [r, clients, vals]))
    # 5. dishonest server on round 2: flips one committed bit -> challengeCell voids the round and pays the bond
    r2 = 2
    tx(C, call("commitRound(uint256,bytes32,bytes32,uint64,uint64)", ["uint256", "bytes32", "bytes32", "uint64", "uint64"], [r2, RL[-1][0], whash, n, K]))
    for i in range(n):
        tx(C, call("commitNonce(uint256,bytes32)", ["uint256", "bytes32"], [r2, keccak(nonces[i])]), frm=acc[1 + i])
    for i in range(n):
        tx(C, call("revealNonce(uint256,bytes32)", ["uint256", "bytes32"], [r2, nonces[i]]), frm=acc[1 + i])
    bad = bytearray(cells[cl]); bad[m >> 3] ^= 1 << (m & 7); bad = bytes(bad)
    cleaves2 = list(cleaves); cleaves2[chal_t * n + chal_k] = keccak(bytes([1, 1, 0]) + chal_t.to_bytes(32, "big") + chal_k.to_bytes(32, "big") + bad)
    TL2 = merkle(pleaves + cleaves2)
    tx(C, call(POST_SIG, POST_TY, [r2, vals, G, TL2[-1][0], ZROOT, prm(n, G)]))
    bal0 = t.get_balance(chal)
    g_fraud_cell = tx(C, cell_args(r2, bad, TL2), chal)
    paid = t.get_balance(chal) - bal0 > 0
    # 6. dishonest permutation on round 3 (server substitutes a chosen permutation)
    r3 = 3
    tx(C, call("commitRound(uint256,bytes32,bytes32,uint64,uint64)", ["uint256", "bytes32", "bytes32", "uint64", "uint64"], [r3, RL[-1][0], whash, n, K]))
    for i in range(n):
        tx(C, call("commitNonce(uint256,bytes32)", ["uint256", "bytes32"], [r3, keccak(nonces[i])]), frm=acc[1 + i])
    for i in range(n):
        tx(C, call("revealNonce(uint256,bytes32)", ["uint256", "bytes32"], [r3, nonces[i]]), frm=acc[1 + i])
    chosen = list(good); chosen[0], chosen[1] = chosen[1], chosen[0]
    pleaves3 = list(pleaves); pleaves3[pt] = keccak(bytes([0, 2]) + pt.to_bytes(32, "big") + b"".join(x.to_bytes(32, "big") for x in chosen))
    TL3 = merkle(pleaves3 + cleaves)
    tx(C, call(POST_SIG, POST_TY, [r3, vals, G, TL3[-1][0], ZROOT, prm(n, G)]))
    # bond already paid out in round 2; the proof is still accepted and voids the round
    g_fraud_perm = tx(C, call("challengePerm(uint256,uint8,uint256,uint16[],bytes32[])", ["uint256", "uint8", "uint256", "uint16[]", "bytes32[]"],
                              [r3, 2, pt, chosen, proof(TL3, pt)]), chal)
    ex = {}
    if n <= 12:
        # 7. exact mode: trace = residual permutations + bit maps of all non-empty coalitions (leaf keccak(0x02, mask, bitmap))
        sbm = {}
        for mask in range(1, 1 << n):
            S = [i for i in range(n) if (mask >> i) & 1]
            sbm[mask] = np.packbits((int_predict(q, g, w, S) == y).astype(np.uint8), bitorder="little").tobytes()
        sleaf = lambda mask, bm: keccak(bytes([2, 0]) + mask.to_bytes(32, "big") + bm)
        sleaves = [sleaf(mk, sbm[mk]) for mk in range(1, 1 << n)]
        TLs = merkle(pleaves + sleaves)
        set_args = lambda rr, mk, bm, tree: call("challengeSet(uint256,uint8,uint256,uint256,uint8,bytes,bytes32[],bytes,bytes32[],uint256[])",
                                ["uint256", "uint8", "uint256", "uint256", "uint8", "bytes", "bytes32[]", "bytes", "bytes32[]", "uint256[]"],
                                [rr, 0, mk, m, int(y[m]), bm, proof(tree, len(pleaves) + mk - 1), rows[m], proof(RL, m), wlist])
        def new_round(rr, root):
            tx(C, call("commitRound(uint256,bytes32,bytes32,uint64,uint64)", ["uint256", "bytes32", "bytes32", "uint64", "uint64"], [rr, RL[-1][0], whash, n, K]))
            for i in range(n):
                tx(C, call("commitNonce(uint256,bytes32)", ["uint256", "bytes32"], [rr, keccak(nonces[i])]), frm=acc[1 + i])
            for i in range(n):
                tx(C, call("revealNonce(uint256,bytes32)", ["uint256", "bytes32"], [rr, nonces[i]]), frm=acc[1 + i])
            return tx(C, call(POST_SIG, POST_TY, [rr, vals, G, root, ZROOT, prm(n, G)]))
        mk = sum(1 << i for i in range(0, n, 2))                       # coalition of the even-indexed clients
        new_round(4, TLs[-1][0])
        honest_set_reverts = all(reverts(C, set_args(4, k_, sbm[k_], TLs), chal) for k_ in (mk, 1, (1 << n) - 1))
        t.mine_blocks(WINDOW + 1)
        g_fin_exact = tx(C, call("finalize(uint256,address[],int256[])", ["uint256", "address[]", "int256[]"], [4, clients, vals]))
        badS = bytearray(sbm[mk]); badS[m >> 3] ^= 1 << (m & 7); badS = bytes(badS)
        sleaves5 = list(sleaves); sleaves5[mk - 1] = sleaf(mk, badS); TL5 = merkle(pleaves + sleaves5)
        new_round(5, TL5[-1][0])
        g_fraud_set = tx(C, set_args(5, mk, badS, TL5), chal)
        t.mine_blocks(WINDOW + 1)
        voided = reverts(C, call("finalize(uint256,address[],int256[])", ["uint256", "address[]", "int256[]"], [5, clients, vals]), server)
        ex = {"fraud_set": g_fraud_set, "honest_set_reverts": honest_set_reverts, "finalize_exact": g_fin_exact,
              "trace_leaves_exact": len(pleaves) + len(sleaves), "trace_depth_exact": len(TLs) - 1,
              "exact_round_voided": voided, "set_bitmap_bytes_total": int(sum(len(b) for b in sbm.values()))}
    out = {"n": n, "source": label, "honest_trace": honest_trace, "deploy": g_deploy, "commit_round": g_commit,
           "commit_nonce_mean": float(np.mean(g_nc)), "reveal_nonce_mean": float(np.mean(g_nr)), "post_estimate": g_post,
           "finalize": g_finalize, "fraud_cell": g_fraud_cell, "fraud_perm": g_fraud_perm, "honest_perm_reverts": honest_perm_reverts,
           "honest_cell_reverts": honest_cell_reverts, "bond_paid_to_challenger": bool(paid), "trace_leaves": len(pleaves) + len(cleaves),
           "trace_depth": len(TL) - 1, "row_bytes": len(rows[0]), "rows_depth": len(RL) - 1, **ex}
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    from flv import cv2
    res = {"solc": "0.8.24 (via-ir, runs=200)", "evm_backend": "py-evm via eth-tester " + __import__("eth_tester").__version__,
           "scale": SCALE, "N_val": N_VAL, "Ts": TS, "T_res": T_RES, "runs": []}
    # ---- n = 10, real dev round
    f = sorted(glob.glob(os.path.join(ROOT, "results", "r3dev", "lgK_fmnist_mixed_s100_*.npz")))[0]
    d = np.load(f); L = torch.as_tensor(d["lg"][2]); y = d["y"]; n = len(d["w"]); full = (1 << n) - 1
    class TG:
        pass
    G = TG(); G.n = n; G.w = d["w"]; G.Z = L[[1 << i for i in range(n)]]; G.logits = lambda m: L[m]
    gfit = cv2.fit_curvature(G, [full ^ (1 << i) for i in range(n)] + [full]).numpy()
    q = np.round(G.Z.numpy() * SCALE).astype(np.int64); gq = np.round(gfit * SCALE).astype(np.int64); w = np.round(d["w"]).astype(np.int64)
    # integer vs float surrogate agreement on 200 seeded permutations x all prefixes x 1000 examples
    agree = []; seed0 = keccak(b"agreement")
    for tt in range(200):
        p = perm_of(seed0, 1, tt, n)
        for k in range(n):
            agree.append(np.mean(int_predict(q, gq, w, p[:k + 1]) == float_predict(q, gq, w, p[:k + 1])))
    res["int_float_agreement_n10"] = float(np.mean(agree))
    # exact mode: agreement over all 2^n - 1 non-empty coalitions x 1000 examples
    agS = [np.mean(int_predict(q, gq, w, [i for i in range(n) if (mk >> i) & 1]) == float_predict(q, gq, w, [i for i in range(n) if (mk >> i) & 1]))
           for mk in range(1, 1 << n)]
    res["int_float_agreement_n10_sets"] = float(np.mean(agS))
    vt = cv2.U(L, torch.as_tensor(y), "acc").double().numpy()
    from flv.games import exact_shapley
    phi = exact_shapley(vt, n)
    res["runs"].append(run(n, q, gq, w, y, phi, float(vt[full] - vt[0]), os.path.basename(f) + " round idx 2 (exact SV as values)", True))
    # ---- n = 50, 100: synthetic rows of the real size
    for n in (50, 100):
        rng = np.random.default_rng(n)
        q = rng.integers(-800, 800, (n, N_VAL, K)); gq = rng.integers(-3000, 3000, (n, N_VAL, K)); w = rng.integers(150, 900, n)
        y = rng.integers(0, K, N_VAL); phi = rng.normal(0, 1e-3, n); phi -= phi.mean() - 0.01 / n
        res["runs"].append(run(n, q, gq, w, y, phi, 0.01, "synthetic rows (gas only)", False))
    json.dump(res, open(os.path.join(ROOT, "results", "chain", "gas_calm.json"), "w"), indent=1)
    print("wrote results/chain/gas_calm.json")
