"""R3 live benchmark (n = 50/100): every estimator against a high-budget antithetic-MC reference.
Usage: bench_live.py <dataset> <scenario> <n> <seed> <out_dir>   (env: DEVICE, REF_PAIRS, REPS, TS, ROUNDS, LOCAL_E)"""
import sys, os, json, time, zlib, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))
import configs
from flv.fl import Federation, cfg_hash
from flv import cv2, estimators as E
from torch.func import functional_call, vmap

ds, sc, n, seed, odir = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
DEV = os.environ.get("DEVICE", "cpu"); ROUNDS = [int(x) for x in os.environ.get("ROUNDS", "0,2,4,6,8").split(",")]
REF_PAIRS = int(os.environ.get("REF_PAIRS", "2000")); REPS = int(os.environ.get("REPS", "5")); TS = int(os.environ.get("TS", "2000"))
LOCAL_E = int(os.environ.get("LOCAL_E", "1")); BUDF = [3, 5, 10, 20]
cfg = configs.make(ds, sc, seed, n=n, rounds=max(ROUNDS) + 1, local_epochs=LOCAL_E)
tag = f"live_{ds}_{sc}_n{n}_s{seed}_E{LOCAL_E}_{cfg_hash(cfg)}"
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


R = cv2.renorm
METH = {
    "calm": lambda G, B, r: cv2.calm(G, B, r, Ts=TS, select=True, combo=True, design="loo"),
    "calm_noshrink": lambda G, B, r: cv2.calm(G, B, r, Ts=TS, select=True, combo=True, shrink=False),
    "calm_nosel": lambda G, B, r: cv2.calm(G, B, r, Ts=TS),
    "cv_js": lambda G, B, r: cv2.calm(G, B, r, Ts=TS, fit=False), "cv_old": lambda G, B, r: cv2.calm(G, B, r, Ts=TS, fit=False, shrink=False),
    "cvbeta_r": lambda G, B, r: cv2.cvbeta(G, B, r, Ts=TS),
    "mc_r": lambda G, B, r: R(E.mc(G, B, r), G), "tmc_r": lambda G, B, r: R(E.tmc(G, B, r), G),
    "gtg_r": lambda G, B, r: R(E.gtg(G, B, r), G), "gtg01_r": lambda G, B, r: R(E.gtg(G, B, r, eps=1e-2), G),
    "kernel": lambda G, B, r: E.kernelshap(G, B, r),
    "owen_r": lambda G, B, r: R(cv2.owen(G, B, r), G), "regmc": lambda G, B, r: cv2.regmc(G, B, r),
}
METH = {k: v for k, v in METH.items() if not os.environ.get("ONLY") or k in os.environ["ONLY"].split(",")}
FIX = {"oa_renorm": lambda G, B, r: cv2.oa_renorm(G, rng=r, Ts=TS), "oa_prop": lambda G, B, r: cv2.oa_renorm(G, rng=r, Ts=TS, mode="prop"),
       "calm_fitonly": lambda G, B, r: cv2.calm(G, 2 * n + 2, r, Ts=TS)}
if os.environ.get("FITDEV"):   # R3 It4 dev only: surrogate-only variants of the fitting designs
    FIX = {"oa_renorm": FIX["oa_renorm"], "calm_fitonly": FIX["calm_fitonly"],
           "fitonly_pairs": lambda G, B, r: cv2.calm(G, 2 * n + 2, r, Ts=TS, design="pairs"),
           "fitonly_strat": lambda G, B, r: cv2.calm(G, 2 * n + 2, r, Ts=TS, design="strat"),
           "fitonly_loopairs": lambda G, B, r: cv2.calm(G, 3 * n + 2, r, Ts=TS, design="loo+pairs")}
    METH.update({"calm_pairs": lambda G, B, r: cv2.calm(G, B, r, Ts=TS, select=True, combo=True, design="pairs"),
                 "calm_strat": lambda G, B, r: cv2.calm(G, B, r, Ts=TS, select=True, combo=True, design="strat"),
                 "calm_loopairs": lambda G, B, r: cv2.calm(G, B, r, Ts=TS, select=True, combo=True, design="loo+pairs")})
    METH = {k: v for k, v in METH.items() if not os.environ.get("ONLY") or k in os.environ["ONLY"].split(",")}

theta = fed.theta.to(DEV); rows = []; t0 = time.time()
for t in range(max(ROUNDS) + 1):
    fed.theta = theta.cpu(); deltas = fed.round_updates(t).to(DEV)
    if t in ROUNDS:
        sing = torch.eye(n, device=DEV)  # coefficient rows of singletons
        Z = coal_logits(sing, theta, deltas); z0 = coal_logits(torch.zeros(1, n, device=DEV), theta, deltas)[0]
        # reference: antithetic permutation MC, evaluated in batches; utilities for both acc and loss
        rng = np.random.default_rng([seed, n, t, 99]); tr = time.time()
        ref = {"acc": [], "loss": []}
        for b0 in range(0, REF_PAIRS, 8):
            ps = [rng.permutation(n) for _ in range(min(8, REF_PAIRS - b0))]
            ps = [q for p in ps for q in (p, p[::-1])]
            P = torch.as_tensor(np.array(ps), device=DEV)
            wp = W[P]; cw = wp.cumsum(1)
            coefs = torch.zeros(len(ps), n, n, device=DEV)
            ar = torch.arange(n, device=DEV)
            mask = (ar[None, :, None] >= ar[None, None, :]).float()       # prefix k includes positions <= k
            coefs.scatter_(2, P[:, None, :].expand(-1, n, -1), (wp[:, None, :] * mask) / cw[:, :, None])
            lg = coal_logits(coefs.reshape(-1, n), theta, deltas, chunk=256).reshape(len(ps), n, *z0.shape)
            for u in ("acc", "loss"):
                uv = cv2.U(lg, yv, u).double(); u0 = float(cv2.U(z0[None], yv, u)[0])
                prev = torch.cat([torch.full((len(ps), 1), u0, dtype=torch.float64, device=DEV), uv[:, :-1]], 1)
                mg = torch.zeros_like(uv).scatter_(1, P, uv - prev)
                ref[u].append((0.5 * (mg[0::2] + mg[1::2])).cpu().numpy())
        t_ref = time.time() - tr
        for u in ("acc", "loss"):
            pm = np.concatenate(ref[u]); rec = {"round": t, "utility": u, "ref": pm.mean(0).tolist(),
                                               "ref_var": (pm.var(0, ddof=1) / len(pm)).tolist(), "t_ref": t_ref, "est": {}}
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
json.dump({"cfg": cfg, "kind": list(fed.kind), "rows": rows, "budf": BUDF, "ref_pairs": REF_PAIRS, "TS": TS}, open(out + ".tmp", "w"))
os.replace(out + ".tmp", out); open(out + ".DONE", "w").write(time.strftime("%F %T"))
log("saved")
