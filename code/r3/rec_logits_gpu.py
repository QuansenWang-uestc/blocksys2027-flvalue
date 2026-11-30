"""R3: record full coalition-logit tables (n <= 12) on GPU for any model (batched with vmap).
Usage: rec_logits_gpu.py <dataset_key> <scenario> <seed> <out_dir>  (env: LOCAL_E, ROUNDS, CHUNK, N, FL_DEVICE=cuda)"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import configs
from flv.fl import Federation, cfg_hash
from torch.func import functional_call, vmap
torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))  # mus1 CPU quota (16 cores per agent)

key, sc, seed, odir = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
E = int(os.environ.get("LOCAL_E", "1")); VAL = [int(x) for x in os.environ.get("ROUNDS", "0,4,8,12,16").split(",")]
n = int(os.environ.get("N", "10")); CH = int(os.environ.get("CHUNK", "16")); DEV = "cuda"
cfg = configs.make(key, sc, seed, local_epochs=E, rounds=max(VAL) + 1, n=n)
out = os.path.join(odir, f"lgK_{key}_{sc}_s{seed}_E{E}_{cfg_hash(cfg)}.npz"); os.makedirs(odir, exist_ok=True)
if os.path.exists(out):
    sys.exit(0)
torch.manual_seed(seed)
fed = Federation(cfg); full = 1 << n; masks = np.arange(full)
model = fed.model.to(DEV).eval(); Xv = fed.Xv.to(DEV)
names = [k for k, _ in model.named_parameters()]; shapes = [p.shape for _, p in model.named_parameters()]
sizes = [p.numel() for _, p in model.named_parameters()]
unflat = lambda th: {k: t.view(s) for k, t, s in zip(names, th.split(sizes), shapes)}
fwd = vmap(lambda th, x: functional_call(model, unflat(th), (x,)), in_dims=(0, None))
W = torch.tensor(fed.w, dtype=torch.float32, device=DEV)
L, KK, TE, TA = [], [], [], []; t0 = time.time()
for t in range(max(VAL) + 1):
    deltas = fed.round_updates(t).to(DEV); theta = fed.theta.to(DEV)
    if t in VAL:
        bits = ((torch.as_tensor(masks, device=DEV)[:, None] >> torch.arange(n, device=DEV)) & 1).float()
        coef = bits * W; s = coef.sum(1, keepdim=True); coef = torch.where(s > 0, coef / s.clamp_min(1e-12), coef)
        outs = []
        with torch.no_grad():
            for c in range(0, full, CH):
                outs.append(fwd(theta[None] + coef[c:c + CH] @ deltas, Xv).float().cpu())
            # time of ONE coalition evaluation (aggregate + forward), as an unbatched server would pay it
            torch.cuda.synchronize(); ts = time.time()
            for m in (3, 5, 9, 17, 33):
                th = theta + coef[m] @ deltas; functional_call(model, unflat(th), (Xv,)).float().cpu()
            torch.cuda.synchronize(); TE.append((time.time() - ts) / 5)
        L.append(torch.cat(outs).numpy()); KK.append((deltas @ deltas.T).double().cpu().numpy())
        print(t, f"{time.time()-t0:.0f}s t_eval={TE[-1]*1e3:.1f}ms", flush=True)
    fed.theta = (theta + (W / W.sum()) @ deltas).cpu()
    with torch.no_grad():
        acc = float((functional_call(model, unflat(fed.theta.to(DEV)), (fed.Xt[:2000].to(DEV),)).argmax(-1).cpu() == fed.yt[:2000]).float().mean())
    TA.append(acc); print("round", t, "test_acc", acc, flush=True)
np.savez_compressed(out + ".tmp.npz", lg=np.stack(L), y=fed.yv.numpy(), w=fed.w, kind=np.array(fed.kind), rounds=np.array(VAL),
                    K=np.stack(KK), t_eval=np.array(TE), test_acc=np.array(TA), cfg=json.dumps(cfg), wall=time.time() - t0)
os.replace(out + ".tmp.npz", out); print("saved", out)
