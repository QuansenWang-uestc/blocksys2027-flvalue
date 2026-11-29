"""Record per-round games. Usage: python run_record.py <dev|test|dsname> [scenario] [seed] ..."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))
from flv.fl import run_game_recording
import configs

which = sys.argv[1]
if which == "dev":
    cfgs = configs.DEV
elif which == "test":
    cfgs = configs.TEST + configs.SANITY
else:
    sc = sys.argv[2]; seeds = [int(s) for s in sys.argv[3:]]
    cfgs = [configs.make(which, sc, s) for s in seeds]
shard = int(os.environ.get("SHARD", "0")); nshard = int(os.environ.get("NSHARD", "1"))
for k, c in enumerate(cfgs):
    if k % nshard == shard:
        run_game_recording(c, log=lambda s: print(time.strftime("%H:%M:%S"), s, flush=True))
