"""Scalability: n in {50, 100}, live utility evaluations (no 2^n table). Reference = antithetic permutation MC with
REF_PAIRS pairs (independent seeds). Usage: python run_scal.py <n> [seed]"""
import sys, os, json, time, zlib, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))
import configs
from flv.fl import Federation, RES, cfg_hash
from flv import games as GM, estimators as E

n = int(sys.argv[1]); seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ROUNDS_VALUED = [int(x) for x in os.environ.get("SCAL_ROUNDS", "0,2,4,6,8").split(",")]; T_RUN = max(ROUNDS_VALUED) + 1
REF_PAIRS = int(os.environ.get("REF_PAIRS", "1000" if n <= 50 else "500")); REPS = 5; TS = int(os.environ.get("SCAL_TS", "4000"))
BUD = [2 * n, 5 * n, 10 * n, 20 * n]
METHODS = ["mc", "anti", "tmc", "gtg", "kernel", "cv"]
cfg = configs.make("fmnist", "mixed", seed, n=n, rounds=T_RUN)
out = os.path.join(os.environ.get("SCAL_OUT", os.path.join(RES, "scal")), f"scal_n{n}_s{seed}_{cfg_hash(cfg)}.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
if os.path.exists(out + ".DONE") or (os.path.exists(out) and os.environ.get("SCAL_SKIP_EXISTING", "1") == "1"):
    print("exists, skipping:", out, flush=True); sys.exit(0)
fed = Federation(cfg); full = (1 << n) - 1; W = torch.tensor(fed.w, dtype=torch.float32)
log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
log(f"n={n} kinds={dict(zip(*np.unique(fed.kind, return_counts=True)))} P={fed.P}")


class LiveGame:
    def __init__(self, deltas, memo, utility, phi_s=None, z=None):
        self.deltas, self.memo, self.n, self.full, self.seen, self.phi_s = deltas, memo, n, full, set(), phi_s
        self.utility = utility; self.z = z

    def _eval(self, m):
        bits = torch.tensor([(m >> i) & 1 for i in range(n)], dtype=torch.float32); c = bits * W
        th = fed.theta + (c / c.sum()) @ self.deltas if c.sum() > 0 else fed.theta
        lg = fed.outputs(th[None], fed.Xv)
        return (float(GM.utility_from_logits(lg, fed.yv, "acc")[0]), float(GM.utility_from_logits(lg, fed.yv, "loss")[0]))

    def v(self, m):
        self.seen.add(m)
        if self.memo is not None:
            if m not in self.memo:
                self.memo[m] = self._eval(m)
            val = self.memo[m]
        else:
            val = self._eval(m)
        return val[0] if self.utility == "acc" else val[1]

    def s(self, m):
        if m == 0:
            return self.v(0)
        idx = [i for i in range(n) if (m >> i) & 1]; w = W[idx]
        lg = (w[:, None, None] * self.z[idx]).sum(0) / w.sum()
        return float(GM.utility_from_logits(lg[None], fed.yv, self.utility)[0])

    @property
    def count(self):
        return len(self.seen)


rows = []; t0 = time.time()
for t in range(T_RUN):
    deltas = fed.round_updates(t)
    if t in ROUNDS_VALUED:
        memo = {}
        sing = fed.coalition_thetas(np.array([1 << i for i in range(n)]), deltas)
        ts0 = time.time()
        z = fed.outputs(sing, fed.Xv); z0 = fed.outputs(fed.theta[None], fed.Xv)[0]
        t_fwd = time.time() - ts0
        for util in ("acc", "loss"):
            rec = {"round": t, "utility": util}
            # reference: antithetic permutation MC with REF_PAIRS pairs on an independent seed stream; we also keep the
            # per-client variance of the reference mean so that error metrics can be corrected for reference noise.
            G = LiveGame(deltas, memo, util); rng = np.random.default_rng([seed, n, t, 99])
            v0 = G.v(0); G.v(full); pm = []
            for _ in range(REF_PAIRS):
                p = rng.permutation(n); acc_m = np.zeros(n)
                for perm in (p, p[::-1]):
                    prev = v0; mk = 0
                    for i in perm:
                        mk |= 1 << int(i); val = G.v(mk); acc_m[i] += val - prev; prev = val
                pm.append(acc_m / 2)
            pm = np.array(pm); ref = pm.mean(0)
            rec["ref"] = ref.tolist(); rec["ref_var"] = (pm.var(0, ddof=1) / len(pm)).tolist(); rec["ref_evals"] = G.count
            ts = time.time(); phis, phis_var = GM.surrogate_phi_mc(z0.numpy(), z.numpy(), fed.w, fed.yv.numpy(), util, TS, np.random.default_rng([seed, n, t, 7]))
            t_sur = time.time() - ts; rec["phi_s"] = phis.tolist(); rec["phi_s_var"] = phis_var.tolist(); rec["t_surrogate"] = t_sur; rec["t_fwd_local"] = t_fwd
            rec["gain"] = G.v(full) - G.v(0)
            for name in METHODS + ["oa", "loo"]:
                for B in ([0] if name in ("oa", "loo") else BUD):
                    for r in range(1 if name in ("oa", "loo") else REPS):
                        Gm = LiveGame(deltas, None if r == 0 else memo, util, phi_s=phis, z=z)
                        rng = np.random.default_rng([seed, zlib.crc32(name.encode()), B, r, t, n])
                        tt = time.time()
                        est = (E.FIXED[name](Gm) if name in ("oa", "loo") else E.METHODS[name](Gm, B, rng))
                        wall = time.time() - tt + (t_sur if name in ("cv", "oa") else 0.0)
                        rows.append({"round": t, "utility": util, "method": name, "B": B, "rep": r, "est": est.tolist(),
                                     "count": Gm.count, "wall": wall if r == 0 else None})
            rec_rows = rec
            rows.append({"ref_record": rec})
            log(f"n={n} round {t} {util} done; memo={len(memo)} elapsed={time.time()-t0:.0f}s")
    fed.theta = fed.coalition_thetas(np.array([full]), deltas)[0]
tmp = out + ".tmp"  # atomic write + DONE marker (round 2)
json.dump({"cfg": cfg, "kind": list(fed.kind), "rows": rows, "budgets": BUD, "rounds": ROUNDS_VALUED,
           "ref_pairs": REF_PAIRS, "TS": TS}, open(tmp, "w"))
os.replace(tmp, out); open(out + ".DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
log(f"saved {out}")
