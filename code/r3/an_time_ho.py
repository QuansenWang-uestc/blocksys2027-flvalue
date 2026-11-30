"""Time-matched view of the held-out results -> results/heldout/time_matched.json.
B (ResNet-18, n=10): time per round = mean distinct evaluations x measured single-evaluation time of that federation
  (t_eval stored in the table npz, aggregate + forward on one RTX 4090) + measured server overhead of the estimator
  (wall time of the call on the cached table, i.e. everything except model evaluations).
C100 (n=100, live): time per round = measured wall time of repetition 0 (includes the real evaluations, one GPU).
Error = mean per-round relative error (accuracy utility) over federations, rounds, repetitions."""
import os, sys, json, glob, collections, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HO = os.path.join(ROOT, "results", "heldout")
out = {}
# ---- B
pts = collections.defaultdict(lambda: collections.defaultdict(lambda: [[], [], []]))  # name -> B -> [time, err, n]
for f in sorted(glob.glob(os.path.join(HO, "bench", "lgK_cifar10_r18m_*.json"))):
    tab = os.path.join(HO, "tables", os.path.basename(f)[:-5] + ".npz")
    te = float(np.mean(np.load(tab)["t_eval"]))
    for rec in json.load(open(f)):
        if rec["utility"] != "acc":
            continue
        ex = np.array(rec["exact"])
        for k, val in rec["est"].items():
            name, B, rep = k.split("|"); e = np.array(val[0])
            p = pts[name][int(B)]
            p[0].append(val[1] * te + (val[2] if len(val) > 2 else 0.0)); p[1].append(np.linalg.norm(e - ex) / np.linalg.norm(ex))
tes = [float(np.mean(np.load(os.path.join(HO, "tables", os.path.basename(f)[:-5] + ".npz"))["t_eval"])) for f in sorted(glob.glob(os.path.join(HO, "bench", "lgK_cifar10_r18m_*.json")))]
if tes:
    out["teval_B_ms"] = 1000 * float(np.mean(tes))
ov = []
for f in sorted(glob.glob(os.path.join(HO, "bench", "lgK_cifar10_r18m_*.json"))):
    for rec in json.load(open(f)):
        for k, val in rec["est"].items():
            if k.split("|")[0] == "calm" and len(val) > 2:
                ov.append(val[2])
out["overhead"] = {"B": float(np.mean(ov))} if ov else {}
out["B"] = {name: [[float(np.mean(v[0])), float(np.mean(v[1]))] for B, v in sorted(d.items())] for name, d in pts.items()}
# ---- C100
pts = collections.defaultdict(lambda: collections.defaultdict(lambda: [[], []]))
for f in sorted(glob.glob(os.path.join(HO, "live", "live_*_n100_*.json"))):
    D = json.load(open(f))
    for rec in D["rows"]:
        if rec["utility"] != "acc":
            continue
        ref = np.array(rec["ref"]); rv = np.array(rec["ref_var"])
        errs = collections.defaultdict(list)
        for k, val in rec["est"].items():
            name, B, rep = k.split("|"); e = np.array(val[0])
            errs[(name, int(B))].append(np.sqrt(max((e - ref) @ (e - ref) - rv.sum(), 0) / max(ref @ ref - rv.sum(), 1e-30)))
            if val[2] is not None:
                pts[name][int(B)][0].append(val[2])
        for (name, B), v in errs.items():
            pts[name][B][1].extend(v)
out["C100"] = {name: [[float(np.mean(v[0])), float(np.mean(v[1]))] for B, v in sorted(d.items()) if v[0]] for name, d in pts.items()}
json.dump(out, open(os.path.join(HO, "time_matched.json"), "w"), indent=1)
for g in ("B", "C100"):
    if g not in out:
        continue
    for name in ("calm", "oa_renorm", "cv_old", "mc_r", "kernel"):
        if name in out[g]:
            print(g, name, " ".join(f"{t:.2f}s:{e:.3f}" for t, e in out[g][name]))
