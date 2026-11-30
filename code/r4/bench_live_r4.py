"""POST-HOC: the estimators added after the confirmation on the group-C federations (n = 50/100).
Same federation code, seeds and estimator RNG convention as code/r3/bench_live.py; the reference is NOT recomputed but taken
from the confirmation output (<ref_json>), and calm / calm_fitonly / oa_renorm are rerun to check that the models are identical.
Usage: bench_live_r4.py <dataset> <scenario> <n> <seed> <out_dir> <ref_json>   (env: DEVICE, REPS, TS, ROUNDS, LOCAL_E, BUDF)"""
import sys, os, json, time, zlib, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))
import configs
from flv.fl import Federation, cfg_hash
from flv import cv2, estimators as E
from torch.func import functional_call, vmap
import new_estimators as N4

ds, sc, n, seed, odir, refj = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
REF = {(r["round"], r["utility"]): r for r in json.load(open(refj))["rows"]}
DEV = os.environ.get("DEVICE", "cpu"); ROUNDS = [int(x) for x in os.environ.get("ROUNDS", "0,2,4,6,8").split(",")]
REF_PAIRS = int(os.environ.get("REF_PAIRS", "2000")); REPS = int(os.environ.get("REPS", "5")); TS = int(os.environ.get("TS", "2000"))
LOCAL_E = int(os.environ.get("LOCAL_E", "1")); BUDF = [int(x) for x in os.environ.get("BUDF", "5").split(",")]
cfg = configs.make(ds, sc, seed, n=n, rounds=max(ROUNDS) + 1, local_epochs=LOCAL_E)
tag = f"live_{ds}_{sc}_n{n}_s{seed}_E{LOCAL_E}_{cfg_hash(cfg)}"
assert os.environ.get("SMOKE") or os.path.basename(refj).startswith(tag), (refj, tag)
out = os.path.join(odir, tag + ".json"); os.makedirs(odir, exist_ok=True)
if os.path.exists(out + ".DONE"):
    print("done already", out); sys.exit(0)
log = lambda s: print(time.strftime("%H:%M:%S"), tag, s, flush=True)
fed = Federation(cfg); full = (1 << n) - 1
model = fed.model.to(DEV).eval(); Xv = fed.Xv.to(DEV); yv = fed.yv.to(DEV)
names = [k for k, _ in model.named_parameters()]; shapes = [p.shape for _, p in model.named_parameters()]
sizes = [p.numel() for _, p in model.named_parameters()]
W = torch.tensor(fed.w, dtype=torch.float32, device=DEV)


def unflat(th):
    return {k: t.view(s) for k, t, s in zip(names, th.split(sizes), shapes)}


fwd = vmap(lambda th, x: functional_call(model, unflat(th), (x,)), in_dims=(0, None))


def coal_logits(coefs, theta, deltas, chunk=64):
    outs = []
    for c in range(0, len(coefs), chunk):
        th = theta[None] + coefs[c:c + chunk] @ deltas
        with torch.no_grad():
            outs.append(fwd(th, Xv))
    return torch.cat(outs)


def coef_of(m):
    b = torch.tensor([(m >> i) & 1 for i in range(n)], dtype=torch.float32, device=DEV); c = b * W
    return c / c.sum() if c.sum() > 0 else c


class LiveGame:
    def __init__(s, theta, deltas, z0, Z, utility, shared):
        s.theta, s.deltas, s.z0, s.Z, s.utility = theta, deltas, z0, Z, utility
        s.n, s.full, s.w, s.y = n, full, fed.w, yv; s.cache = set(); s.lg = shared   # shared: mask -> logits (memo)
        s.t_eval = 0.0

    def logits(s, m):
        s.cache.add(m)
        if m not in s.lg:
            t = time.time(); s.lg[m] = coal_logits(coef_of(m)[None], s.theta, s.deltas)[0]; s.t_eval += time.time() - t
        return s.lg[m]

    def v(s, m):
        return float(cv2.U(s.logits(m)[None], s.y, s.utility)[0])

    @property
    def count(s):
        return len(s.cache)


METH = {
    "calm": lambda G, B, r: cv2.calm(G, B, r, Ts=TS, select=True, combo=True, design="loo"),
    "sl_res": N4.sl_res, "sl_calm": N4.sl_calm, "ssvarm": N4.ssvarm, "levshap": N4.levshap, "ipss": N4.ipss, "cvbeta_reg": N4.cvbeta_reg,
    "sc_curv_res": N4.sc_curv_res, "sc_curv_calm": N4.sc_curv_calm,
}
METH = {k: v for k, v in METH.items() if not os.environ.get("ONLY") or k in os.environ["ONLY"].split(",")}
FIX = {"oa_renorm": lambda G, B, r: cv2.oa_renorm(G, rng=r, Ts=TS), "calm_fitonly": lambda G, B, r: cv2.calm(G, 2 * n + 2, r, Ts=TS),
       "sl": lambda G, B, r: N4.sl(G), "loo_r": lambda G, B, r: N4.loo_r(G),
       "ua_r": lambda G, B, r: N4.ua_r(G, rng=r), "sc_curv": lambda G, B, r: N4.sc_curv(G, rng=r)}   # utility forms: SV by 2000 permutations

theta = fed.theta.to(DEV); rows = []; t0 = time.time()
for t in range(max(ROUNDS) + 1):
    fed.theta = theta.cpu(); deltas = fed.round_updates(t).to(DEV)
    if t in ROUNDS:
        sing = torch.eye(n, device=DEV)  # coefficient rows of singletons
        Z = coal_logits(sing, theta, deltas); z0 = coal_logits(torch.zeros(1, n, device=DEV), theta, deltas)[0]
        t_ref = 0.0
        for u in ("acc", "loss"):
            R0 = next(iter(REF.values())) if os.environ.get("SMOKE") else REF[(t, u)]; rec = {"round": t, "utility": u, "ref": R0["ref"], "ref_var": R0["ref_var"], "t_ref": None, "est": {}}
            memo = {}
            for name, fn in list(FIX.items()) + list(METH.items()):
                for Bf in ([0] if name in FIX else BUDF):
                    B = Bf * n
                    for rep in range(1 if name in ("oa_renorm", "oa_prop") else REPS):
                        G = LiveGame(theta, deltas, z0, Z, u, memo if rep > 0 else {})
                        rng = np.random.default_rng([seed, zlib.crc32(name.encode()), B, rep, t, n])
                        tt = time.time(); e = fn(G, B, rng); wall = time.time() - tt
                        rec["est"][f"{name}|{B}|{rep}"] = [list(map(float, e)), G.count, wall if rep == 0 else None, G.t_eval if rep == 0 else None]
            rows.append(rec); log(f"round {t} {u} done; elapsed {time.time()-t0:.0f}s (ref {t_ref:.0f}s)")
    theta = theta + (W / W.sum()) @ deltas
json.dump({"cfg": cfg, "kind": list(fed.kind), "rows": rows, "budf": BUDF, "ref_from": os.path.basename(refj), "TS": TS, "posthoc": True}, open(out + ".tmp", "w"))
os.replace(out + ".tmp", out); open(out + ".DONE", "w").write(time.strftime("%F %T"))
log("saved")
