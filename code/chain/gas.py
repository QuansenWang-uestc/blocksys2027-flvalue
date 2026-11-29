"""Compile RewardLedger.sol (solc 0.8.24) and measure gas on a local py-evm chain (eth-tester).
Writes results/chain/gas.json."""
import json, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
os.environ.setdefault("SOLCX_BINARY_PATH", os.path.join(os.path.dirname(HERE), ".solcx"))
import solcx
from eth_tester import EthereumTester, PyEVMBackend
from eth_abi import encode
from eth_utils import function_signature_to_4byte_selector as sel, keccak, to_checksum_address

src = open(os.path.join(HERE, "RewardLedger.sol")).read()
out = solcx.compile_source(src, output_values=["abi", "bin"], solc_version="0.8.24", optimize=True, optimize_runs=200)
art = out["<stdin>:RewardLedger"]
backend = PyEVMBackend.from_mnemonic("test test test test test test test test test test test junk", num_accounts=170)
t = EthereumTester(backend)
acc = t.get_accounts(); server = acc[0]


def tx(to, data, frm=server):
    h = t.send_transaction({"from": frm, "to": to, "data": data, "gas": 15_000_000, "value": 0,
                            "max_fee_per_gas": 10**10, "max_priority_fee_per_gas": 10**9})
    r = t.get_transaction_receipt(h)
    assert r["status"] == 1, r
    return r["gas_used"]


def call(fn, types, args):
    return "0x" + (sel(fn) + encode(types, args)).hex()


h = t.send_transaction({"from": server, "data": "0x" + art["bin"], "gas": 8_000_000, "value": 0,
                        "max_fee_per_gas": 10**10, "max_priority_fee_per_gas": 10**9})
rc = t.get_transaction_receipt(h); C = rc["contract_address"]; deploy_gas = rc["gas_used"]


def fixed_point(phi, gain, scale=10**6):
    """Round values to integers whose sum equals round(gain*scale) (largest-remainder rule)."""
    x = np.asarray(phi) * scale; target = int(round(gain * scale)); f = np.floor(x).astype(np.int64)
    rem = target - int(f.sum()); order = np.argsort(-(x - f))
    f[order[:rem]] += 1 if rem >= 0 else 0
    if rem < 0:
        f[np.argsort(x - f)[:(-rem)]] -= 1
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
        sib = idx ^ 1
        if sib < len(L):
            pr.append(L[sib])
        idx //= 2
    return pr


res = {"deploy_gas": deploy_gas, "solc": "0.8.24", "optimizer_runs": 200,
       "evm_backend": "py-evm via eth-tester " + __import__("eth_tester").__version__, "rows": []}
rng = np.random.default_rng(0); rnd = 0
res["evm_fork"] = type(backend.chain.get_vm()).__name__
start = {10: 1, 50: 11, 100: 61}
for n in (10, 50, 100):
    clients = [to_checksum_address(a) for a in acc[start[n]:start[n] + n]]
    for rep in range(2):  # rep 0: first credit write for these clients; rep 1: warm storage
        rnd += 1
        phi = rng.normal(0, 0.01, n); gain = float(phi.sum())
        vals, G = fixed_point(phi, gain)
        g_commit = tx(C, call("commitUpdates(uint256,bytes32)", ["uint256", "bytes32"], [rnd, keccak(b"round%d" % rnd)]))
        t.mine_blocks(2)
        g_settle = tx(C, call("settleRound(uint256,address[],int256[],int256)", ["uint256", "address[]", "int256[]", "int256"],
                              [rnd, clients, vals, G]))
        # Merkle variant on a separate round id
        rnd += 1
        g_commit2 = tx(C, call("commitUpdates(uint256,bytes32)", ["uint256", "bytes32"], [rnd, keccak(b"round%d" % rnd)]))
        t.mine_blocks(2)
        leaves = [keccak(bytes.fromhex(c[2:]) + int(v).to_bytes(32, "big", signed=True)) for c, v in zip(clients, vals)]
        layers = merkle(leaves); root = layers[-1][0]
        g_root = tx(C, call("commitValueRoot(uint256,bytes32,int256)", ["uint256", "bytes32", "int256"], [rnd, root, G]))
        claims = [tx(C, call("claim(uint256,int256,bytes32[])", ["uint256", "int256", "bytes32[]"], [rnd, v, proof(layers, i)]), frm=acc[start[n] + i])
                  for i, v in enumerate(vals)]
        res["rows"].append({"n": n, "warm": rep, "commit": g_commit, "settle_direct": g_settle,
                            "commit_merkle": g_commit2, "root": g_root, "claim_mean": float(np.mean(claims)),
                            "claim_max": int(np.max(claims)), "claims_total": int(np.sum(claims))})
        print(res["rows"][-1], flush=True)
# negative test: budget-balance violation must revert
rnd += 1; tx(C, call("commitUpdates(uint256,bytes32)", ["uint256", "bytes32"], [rnd, keccak(b"bad")])); t.mine_blocks(2)
try:
    clients = [to_checksum_address(a) for a in acc[1:11]]
    tx(C, call("settleRound(uint256,address[],int256[],int256)", ["uint256", "address[]", "int256[]", "int256"], [rnd, clients, [1] * 10, 11]))
    res["unbalanced_reverts"] = False
except Exception as e:
    res["unbalanced_reverts"] = True
os.makedirs(os.path.join(ROOT, "results", "chain"), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, "results", "chain", "gas.json"), "w"), indent=1)
print("deploy", deploy_gas, "unbalanced_reverts", res["unbalanced_reverts"])
