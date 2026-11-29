"""Round 2 sensitivity analysis: record per-round games with more local epochs (configs.SENS) into results/sens/games,
then run every frozen estimator offline into results/sens/offline. Resumable (cached files are skipped).
Usage: SHARD=k NSHARD=m python run_sens.py"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))
import configs
from flv.fl import run_game_recording, RES
import run_offline as RO

GD = os.path.join(RES, "sens", "games"); RO.OUT = os.path.join(RES, "sens", "offline")
os.makedirs(GD, exist_ok=True); os.makedirs(RO.OUT, exist_ok=True)
shard = int(os.environ.get("SHARD", "0")); nshard = int(os.environ.get("NSHARD", "1"))
log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
for k, c in enumerate(configs.SENS):
    if k % nshard != shard:
        continue
    p = run_game_recording(c, out_dir=GD, log=log)
    for u in ("acc", "loss"):
        RO.process(p, u)
log("ALL DONE")
open(os.path.join(RES, "sens", f"DONE_shard{shard}of{nshard}"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
