"""Federated simulation that records, for every round, the data needed to define the per-round
reconstruction game v_t(S) = U(theta_t + sum_{i in S} w_i Delta_i / sum_{i in S} w_i)."""
import hashlib, json, os, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from . import data as D, models as M

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results")


def cfg_hash(cfg):
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def dirichlet_partition(y, n, alpha, rng, min_size=20):
    K = int(y.max()) + 1
    for _ in range(100):
        idx = [[] for _ in range(n)]
        for c in range(K):
            ic = np.where(y == c)[0]; rng.shuffle(ic)
            p = rng.dirichlet(alpha * np.ones(n))
            cuts = (np.cumsum(p) * len(ic)).astype(int)[:-1]
            for i, part in enumerate(np.split(ic, cuts)):
                idx[i] += part.tolist()
        if min(len(a) for a in idx) >= min_size:
            return [np.array(sorted(a)) for a in idx]
    raise RuntimeError("partition failed")


class Federation:
    def __init__(self, cfg):
        self.cfg = cfg
        torch.manual_seed(cfg["seed"]); rng = np.random.default_rng(cfg["seed"])
        Xtr, ytr, Xte, yte, K = D.load(cfg["dataset"])
        self.K = K
        sub = rng.choice(len(Xtr), size=min(cfg["train_size"], len(Xtr)), replace=False)
        Xtr, ytr = Xtr[sub], ytr[sub]
        perm = rng.permutation(len(Xte))
        vi, ti = perm[:cfg["val_size"]], perm[cfg["val_size"]:cfg["val_size"] + cfg["test_size"]]
        self.Xv, self.yv, self.Xt, self.yt = Xte[vi], yte[vi], Xte[ti], yte[ti]
        n = cfg["n"]
        parts = dirichlet_partition(ytr.numpy(), n, cfg["alpha"], rng)
        self.client_x, self.client_y, self.kind = [], [], ["honest"] * n
        sc = cfg["scenario"]
        for i in range(n):
            self.client_x.append(Xtr[parts[i]]); self.client_y.append(ytr[parts[i]].clone())
        if sc == "mixed":
            n_noisy = max(2, round(0.2 * n)) if n > 10 else 2
            n_free = max(1, round(0.1 * n)) if n > 10 else 1
            noisy = list(range(n_noisy)); free = list(range(n_noisy, n_noisy + n_free))
            dup_src, dup = (n_noisy + n_free + 1, n_noisy + n_free) if n == 10 else (None, None)
            for i in noisy:
                yy = self.client_y[i]; flip = torch.from_numpy(rng.random(len(yy)) < cfg["noise_frac"])
                yy[flip] = torch.from_numpy(rng.integers(0, K, int(flip.sum())))
                self.kind[i] = "noisy"
            for i in free:
                self.kind[i] = "freerider"
            if dup is not None:
                self.client_x[dup], self.client_y[dup] = self.client_x[dup_src].clone(), self.client_y[dup_src].clone()
                self.kind[dup] = "duplicate"
        sizes = np.array([len(y) for y in self.client_y], dtype=np.float64)
        honest_mean = sizes[[k != "freerider" for k in self.kind]].mean()
        self.w = np.array([honest_mean if k == "freerider" else s for k, s in zip(self.kind, sizes)])
        d_in = Xtr[0].numel()
        self.model = M.make(cfg["model"], cfg["dataset"], K, d_in)
        self.theta = parameters_to_vector(self.model.parameters()).detach().clone()
        self.P = self.theta.numel()
        self.rng = rng

    def local_update(self, i, rnd):
        cfg = self.cfg; dev = os.environ.get("FL_DEVICE", "cpu")  # R3: optional GPU training (cpu = original path)
        self.model.to(dev); th0 = self.theta.to(dev)
        vector_to_parameters(th0.clone(), self.model.parameters())
        opt = torch.optim.SGD(self.model.parameters(), lr=cfg["lr"], momentum=cfg.get("momentum", 0.0))  # R3: key absent in R1/R2 configs
        X, Y = self.client_x[i], self.client_y[i]
        g = torch.Generator().manual_seed(cfg["seed"] * 100003 + rnd * 1009 + i)
        self.model.train()
        for _ in range(cfg["local_epochs"]):
            order = torch.randperm(len(Y), generator=g)
            for b in range(0, len(Y), cfg["batch"]):
                bi = order[b:b + cfg["batch"]]
                opt.zero_grad(); F.cross_entropy(self.model(X[bi].to(dev)), Y[bi].to(dev)).backward(); opt.step()
        return (parameters_to_vector(self.model.parameters()).detach() - th0).cpu()

    def round_updates(self, rnd):
        deltas = [None] * self.cfg["n"]
        for i, k in enumerate(self.kind):
            if k != "freerider":
                deltas[i] = self.local_update(i, rnd)
        hn = np.mean([float(d.norm()) for d in deltas if d is not None])
        g = torch.Generator().manual_seed(self.cfg["seed"] * 7919 + rnd)
        for i, k in enumerate(self.kind):
            if k == "freerider":
                z = torch.randn(self.P, generator=g); deltas[i] = z / z.norm() * hn
        return torch.stack(deltas)

    @torch.no_grad()
    def outputs(self, thetas, X, chunk=1):
        """logits for each parameter vector in thetas (C x P) on X -> (C, m, K)"""
        self.model.eval(); outs = []
        for th in thetas:
            vector_to_parameters(th.clone(), self.model.parameters())
            outs.append(self.model(X))
        return torch.stack(outs)

    def coalition_thetas(self, masks, deltas):
        n = self.cfg["n"]; w = torch.tensor(self.w, dtype=torch.float32)
        if n <= 62:  # int64 bit masks (the path used for every n <= 50 run)
            bits = ((torch.as_tensor(masks)[:, None] >> torch.arange(n)) & 1).float()
        else:  # n > 62: masks are Python ints (object arrays); same bits, computed without int64 overflow
            bits = torch.tensor([[(int(m) >> i) & 1 for i in range(n)] for m in masks], dtype=torch.float32)
        coef = bits * w; s = coef.sum(1, keepdim=True); coef = torch.where(s > 0, coef / s.clamp_min(1e-12), coef)
        return self.theta[None] + coef @ deltas

    def utilities(self, logits, y):
        acc = (logits.argmax(-1) == y).float().mean(-1)
        loss = torch.stack([F.cross_entropy(l, y) for l in logits])
        return acc, loss


def run_game_recording(cfg, out_dir=None, log=print):
    """Simulate FL and store per-round utility tables (all 2^n coalitions) plus surrogate inputs."""
    out_dir = out_dir or os.path.join(RES, "games")
    os.makedirs(out_dir, exist_ok=True)
    h = cfg_hash(cfg); path = os.path.join(out_dir, f"{cfg['dataset']}_{cfg['model']}_{cfg['scenario']}_s{cfg['seed']}_{h}.npz")
    if os.path.exists(path):
        log(f"cached {path}"); return path
    t0 = time.time(); fed = Federation(cfg); n = cfg["n"]; T = cfg["rounds"]
    full = 1 << n; masks_all = np.arange(full)
    vacc = np.zeros((T, full), np.float32); vloss = np.zeros((T, full), np.float32)
    z0 = []; zi = []; norms = np.zeros((T, n), np.float32); test_acc = []; t_eval = []
    for t in range(T):
        deltas = fed.round_updates(t)
        norms[t] = deltas.norm(dim=1).numpy()
        te = time.time()
        for c0 in range(0, full, 64):
            ms = masks_all[c0:c0 + 64]
            th = fed.coalition_thetas(ms, deltas)
            lg = fed.outputs(th, fed.Xv)
            a, l = fed.utilities(lg, fed.yv)
            vacc[t, c0:c0 + 64] = a.numpy(); vloss[t, c0:c0 + 64] = -l.numpy()
            if c0 == 0:
                z0.append(lg[0].numpy())
        t_eval.append((time.time() - te) / full)
        sing = fed.coalition_thetas(np.array([1 << i for i in range(n)]), deltas)
        zi.append(fed.outputs(sing, fed.Xv).numpy())
        fed.theta = fed.coalition_thetas(np.array([full - 1]), deltas)[0]
        ta = fed.utilities(fed.outputs(fed.theta[None], fed.Xt), fed.yt)[0].item(); test_acc.append(ta)
        log(f"[{cfg['dataset']} {cfg['scenario']} s{cfg['seed']}] round {t} test_acc={ta:.4f} vN={vacc[t,-1]:.4f} v0={vacc[t,0]:.4f} "
            f"eval/coal={t_eval[-1]*1e3:.2f}ms elapsed={time.time()-t0:.0f}s")
    tmp = path[:-4] + ".tmp.npz"  # atomic write (round 2)
    np.savez_compressed(tmp, vacc=vacc, vloss=vloss, z0=np.stack(z0), zi=np.stack(zi), yval=fed.yv.numpy(),
                        w=fed.w, kind=np.array(fed.kind), norms=norms, test_acc=np.array(test_acc),
                        t_eval=np.array(t_eval), cfg=json.dumps(cfg), wall=time.time() - t0)
    os.replace(tmp, path)
    log(f"saved {path} in {time.time()-t0:.0f}s")
    return path
