"""Gas of an honest CalmLedger round in steady state (credit slots already non-zero from an earlier round),
versus the first round (cold, zero -> non-zero credit writes reported in Table 2), for both seed sources: client
commit-reveal nonces (rounds 1-3) and a future block hash fixed at commitment (beacon mode, rounds 4-6).
Synthetic values and roots (gas depends on sizes only). Writes results/chain/gas_steady.json."""
import json, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
CH = os.path.join(ROOT, "code", "chain")
os.environ.setdefault("SOLCX_BINARY_PATH", os.path.join(ROOT, "code", ".solcx"))
import solcx
from eth_tester import EthereumTester, PyEVMBackend
from eth_abi import encode
from eth_utils import function_signature_to_4byte_selector as sel, keccak, to_checksum_address
art = solcx.compile_source(open(os.path.join(CH, "CalmLedger.sol")).read(), output_values=["abi", "bin"], solc_version="0.8.24",
                           optimize=True, optimize_runs=200, via_ir=True)["<stdin>:CalmLedger"]
K = 10
POST_SIG = "postEstimate(uint256,int256[],int256,bytes32,bytes32,(uint32,uint32,uint32,uint32,uint32,uint32))"
POST_TY = ["uint256", "int256[]", "int256", "bytes32", "bytes32", "(uint32,uint32,uint32,uint32,uint32,uint32)"]
out = {"note": "honest rounds, synthetic values; round 1 = first credit writes (cold, zero->nonzero), rounds 2-3 = steady state; beacon_rounds: seed from a future block hash, all credit slots already written", "runs": []}
for n in (10, 50, 100):
    backend = PyEVMBackend.from_mnemonic("test test test test test test test test test test test junk", num_accounts=n + 2)
    t = EthereumTester(backend); acc = t.get_accounts(); server = acc[0]
    clients = [to_checksum_address(a) for a in acc[1:n + 1]]
    call = lambda fn, ty, a: "0x" + (sel(fn) + encode(ty, a)).hex()
    def tx(to, data, frm=server, value=0):
        h = t.send_transaction({"from": frm, "to": to, "data": data, "gas": 29_000_000, "value": value,
                                "max_fee_per_gas": 10**10, "max_priority_fee_per_gas": 10**9})
        r = t.get_transaction_receipt(h); assert r["status"] == 1, r; return r["gas_used"]
    W = 2
    h = t.send_transaction({"from": server, "data": "0x" + art["bin"] + encode(["address[]", "uint256"], [clients, W]).hex(), "gas": 15_000_000,
                            "value": 10**18, "max_fee_per_gas": 10**10, "max_priority_fee_per_gas": 10**9})
    C = t.get_transaction_receipt(h)["contract_address"]
    rng = np.random.default_rng(n); rec = {"n": n, "rounds": []}
    for r in (1, 2, 3):
        g = {}
        g["commit"] = tx(C, call("commitRound(uint256,bytes32,bytes32,uint64,uint64)", ["uint256", "bytes32", "bytes32", "uint64", "uint64"],
                                 [r, keccak(b"rows%d" % r), keccak(b"w"), n, K]))
        nonces = [keccak(b"n%d_%d" % (r, i)) for i in range(n)]
        g["nonce"] = float(np.mean([tx(C, call("commitNonce(uint256,bytes32)", ["uint256", "bytes32"], [r, keccak(nonces[i])]), frm=acc[1 + i]) for i in range(n)]))
        g["nonce"] += float(np.mean([tx(C, call("revealNonce(uint256,bytes32)", ["uint256", "bytes32"], [r, nonces[i]]), frm=acc[1 + i]) for i in range(n)]))
        vals = [int(x) for x in rng.integers(1, 2000, n)]; G = sum(vals)
        g["post"] = tx(C, call(POST_SIG, POST_TY, [r, vals, G, keccak(b"trace%d" % r), keccak(b"stats%d" % r), (3, 2000, 10**6, 5 * n, 0, G)]))
        t.mine_blocks(W + 1)
        g["finalize"] = tx(C, call("finalize(uint256,address[],int256[])", ["uint256", "address[]", "int256[]"], [r, clients, vals]))
        g["total"] = g["commit"] + n * g["nonce"] + g["post"] + g["finalize"]
        rec["rounds"].append(g)
    for r in (4, 5, 6):          # beacon mode: no client transactions
        g = {}
        g["commit"] = tx(C, call("commitRoundBeacon(uint256,bytes32,bytes32,uint64,uint64,uint64)", ["uint256", "bytes32", "bytes32", "uint64", "uint64", "uint64"],
                                 [r, keccak(b"rows%d" % r), keccak(b"w"), n, K, 1]))
        t.mine_blocks(1)
        g["fix_seed"] = tx(C, call("fixSeed(uint256)", ["uint256"], [r]))
        vals = [int(x) for x in rng.integers(1, 2000, n)]; G = sum(vals)
        g["post"] = tx(C, call(POST_SIG, POST_TY, [r, vals, G, keccak(b"trace%d" % r), keccak(b"stats%d" % r), (3, 2000, 10**6, 5 * n, 0, G)]))
        t.mine_blocks(W + 1)
        g["finalize"] = tx(C, call("finalize(uint256,address[],int256[])", ["uint256", "address[]", "int256[]"], [r, clients, vals]))
        g["total"] = g["commit"] + g["fix_seed"] + g["post"] + g["finalize"]
        rec.setdefault("beacon_rounds", []).append(g)
    print(json.dumps(rec), flush=True); out["runs"].append(rec)
json.dump(out, open(os.path.join(ROOT, "results", "chain", "gas_steady.json"), "w"), indent=1)
