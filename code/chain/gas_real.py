"""Round 2: settle REAL CV-Shapley estimates on a local py-evm chain (eth-tester) and measure gas.
n = 10: all 20 rounds of each Fashion-MNIST federation (mixed, seed 0) at B = 80, repetition 0 (results/offline).
n = 50 / 100: the 5 valued rounds of the scalability run (seed 0) at B = 10n, repetition 0 (results/scal).
Each round: commitUpdates -> settleRound (direct mode, on-chain budget-balance check) on one contract, and
commitUpdates -> commitValueRoot -> n claims (Merkle mode) on a second contract. Writes results/chain/gas_real.json."""
import json, os, sys, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
os.environ.setdefault("SOLCX_BINARY_PATH", os.path.join(os.path.dirname(HERE), ".solcx"))
import solcx
from eth_tester import EthereumTester, PyEVMBackend
from eth_abi import encode
from eth_utils import function_signature_to_4byte_selector as sel, keccak, to_checksum_address

src = open(os.path.join(HERE, "RewardLedger.sol")).read()
art = solcx.compile_source(src, output_values=["abi", "bin"], solc_version="0.8.24", optimize=True, optimize_runs=200)["<stdin>:RewardLedger"]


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


def run(n, rounds, label):
    """rounds: list of (values, gain). Fresh chain per n so that the first round is a cold write."""
    backend = PyEVMBackend.from_mnemonic("test test test test test test test test test test test junk", num_accounts=n + 1)
    t = EthereumTester(backend); acc = t.get_accounts(); server = acc[0]

    def tx(to, data, frm=server):
        h = t.send_transaction({"from": frm, "to": to, "data": data, "gas": 15_000_000, "value": 0,
                                "max_fee_per_gas": 10**10, "max_priority_fee_per_gas": 10**9})
        r = t.get_transaction_receipt(h); assert r["status"] == 1, r; return r["gas_used"]

    def deploy():
        h = t.send_transaction({"from": server, "data": "0x" + art["bin"], "gas": 8_000_000, "value": 0,
                                "max_fee_per_gas": 10**10, "max_priority_fee_per_gas": 10**9})
        rc = t.get_transaction_receipt(h); return rc["contract_address"], rc["gas_used"]

    call = lambda fn, ty, a: "0x" + (sel(fn) + encode(ty, a)).hex()
    C1, dg = deploy(); C2, _ = deploy()
    clients = [to_checksum_address(a) for a in acc[1:n + 1]]
    out = []
    for r, (phi, gain) in enumerate(rounds, start=1):
        vals, G = fixed_point(phi, gain); assert vals is not None
        g_commit = tx(C1, call("commitUpdates(uint256,bytes32)", ["uint256", "bytes32"], [r, keccak(b"u%d" % r)]))
        t.mine_blocks(2)
        g_settle = tx(C1, call("settleRound(uint256,address[],int256[],int256)", ["uint256", "address[]", "int256[]", "int256"],
                               [r, clients, vals, G]))
        tx(C2, call("commitUpdates(uint256,bytes32)", ["uint256", "bytes32"], [r, keccak(b"u%d" % r)])); t.mine_blocks(2)
        leaves = [keccak(bytes.fromhex(c[2:]) + int(v).to_bytes(32, "big", signed=True)) for c, v in zip(clients, vals)]
        layers = merkle(leaves)
        g_root = tx(C2, call("commitValueRoot(uint256,bytes32,int256)", ["uint256", "bytes32", "int256"], [r, layers[-1][0], G]))
        claims = [tx(C2, call("claim(uint256,int256,bytes32[])", ["uint256", "int256", "bytes32[]"], [r, v, proof(layers, i)]),
                     frm=acc[1 + i]) for i, v in enumerate(vals)]
        out.append({"round": r, "commit": g_commit, "settle_direct": g_settle, "root": g_root,
                    "claim_mean": float(np.mean(claims)), "claims_total": int(np.sum(claims)),
                    "n_negative": int(sum(v < 0 for v in vals))})
    # the on-chain credit must equal the sum of the settled fixed-point values (direct mode)
    tot = [0] * n
    for phi, gain in rounds:
        vals, _ = fixed_point(phi, gain)
        tot = [a + b for a, b in zip(tot, vals)]
    def credit(c):
        raw = t.call({"from": server, "to": C1, "data": call("credit(address)", ["address"], [c])})
        raw = bytes.fromhex(raw[2:]) if isinstance(raw, str) else bytes(raw)
        return int.from_bytes(raw, "big", signed=True)
    cred = [credit(c) for c in clients]
    fork = type(backend.chain.get_vm()).__name__
    print(label, "deploy", dg, "credit check", cred == tot, flush=True)
    return {"n": n, "source": label, "evm_fork": fork, "deploy_gas": dg, "credit_matches": bool(cred == tot), "rounds": out}


res = {"solc": "0.8.24", "optimizer_runs": 200, "evm_backend": "py-evm via eth-tester " + __import__("eth_tester").__version__,
       "runs": []}
# n = 10: real CV-Shapley estimates, B = 80, repetition 0, all 20 rounds
f10 = sorted(glob.glob(os.path.join(ROOT, "results", "offline", "fmnist_mlp_mixed_s0_*_acc.npz")))[0]
d = np.load(f10); B = list(d["budgets"]); est = d["est_cv"][B.index(80), 0]; gain = d["gain"]
res["runs"].append(run(10, [(est[t], float(gain[t])) for t in range(len(gain))], os.path.basename(f10) + " est_cv[B=80, rep 0]"))
for n in (50, 100):
    fl = sorted(glob.glob(os.path.join(ROOT, "results", "scal", f"scal_n{n}_s0_*.json")))
    if not fl:
        print("missing scal", n); continue
    D = json.load(open(fl[0]))
    refs = {r["ref_record"]["round"]: r["ref_record"]["gain"] for r in D["rows"] if "ref_record" in r and r["ref_record"]["utility"] == "acc"}
    rows = {r["round"]: r["est"] for r in D["rows"] if r.get("utility") == "acc" and r.get("method") == "cv" and r.get("B") == 10 * n and r.get("rep") == 0}
    res["runs"].append(run(n, [(np.array(rows[t]), float(refs[t])) for t in sorted(rows)], os.path.basename(fl[0]) + f" cv[B={10*n}, rep 0]"))
json.dump(res, open(os.path.join(ROOT, "results", "chain", "gas_real.json"), "w"), indent=1)
print("wrote results/chain/gas_real.json")
