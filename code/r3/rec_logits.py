"""R3 dev: record full coalition logits (n=10) for valued rounds so surrogate designs can be compared offline.
Usage: rec_logits.py <dataset> <scenario> <seed> [local_epochs]"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.set_num_threads(1)
import configs
from flv.fl import Federation, RES, cfg_hash
ds, sc, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); E = int(sys.argv[4]) if len(sys.argv) > 4 else 1
VAL = [int(x) for x in os.environ.get("VAL_ROUNDS", "0,4,8,12,16").split(",")]
cfg = configs.make(ds, sc, seed, local_epochs=E, rounds=max(VAL) + 1)
out = os.path.join(RES, "r3dev", f"lgK_{ds}_{sc}_s{seed}_E{E}_{cfg_hash(cfg)}.npz")
if os.path.exists(out): sys.exit(0)
fed = Federation(cfg); n = cfg["n"]; full = 1 << n; masks = np.arange(full); L = []; KK = []; t0 = time.time()
for t in range(max(VAL) + 1):
    deltas = fed.round_updates(t)
    if t in VAL:
        lg = torch.cat([fed.outputs(fed.coalition_thetas(masks[c:c + 64], deltas), fed.Xv) for c in range(0, full, 64)])
        L.append(lg.numpy().astype(np.float32)); KK.append((deltas @ deltas.T).double().numpy()); print(t, time.time() - t0, flush=True)
    fed.theta = fed.coalition_thetas(np.array([full - 1]), deltas)[0]
np.savez_compressed(out + ".tmp.npz", lg=np.stack(L), y=fed.yv.numpy(), w=fed.w, kind=np.array(fed.kind), K=np.stack(KK), rounds=np.array(VAL), cfg=json.dumps(cfg))
os.replace(out + ".tmp.npz", out); print("saved", out)
