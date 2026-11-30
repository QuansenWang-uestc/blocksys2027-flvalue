"""Check that the post-hoc rerun (bench_r4.py) reproduces the confirmation run's CALM, fit-only and OA estimates exactly
(same tables, seeds and code), so the post-hoc comparisons are against the same CALM numbers. Writes consistency.json."""
import os, json, glob, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(ROOT, "results", "heldout", "posthoc_r4"); Bd = os.path.join(ROOT, "results", "heldout", "bench")
mx = 0.0; n = 0
for f in sorted(glob.glob(os.path.join(P, "lgK_*.json"))):
    A = json.load(open(f)); C = json.load(open(os.path.join(Bd, os.path.basename(f))))
    idx = {(r["round"], r["utility"]): r for r in C}
    for r in A:
        c = idx[(r["round"], r["utility"])]
        for k, v in r["est"].items():
            if k.split("|")[0] in ("calm", "calm_fitonly", "oa_renorm"):
                mx = max(mx, float(np.max(np.abs(np.array(v[0]) - np.array(c["est"][k][0]))))); n += 1
mxc = 0.0; nc = 0; L = os.path.join(ROOT, "results", "heldout", "posthoc_r4_live"); Lo = os.path.join(ROOT, "results", "heldout", "live")
for f in sorted(glob.glob(os.path.join(L, "live_*.json"))):
    A = json.load(open(f)); C = json.load(open(os.path.join(Lo, os.path.basename(f))))
    idx = {(r["round"], r["utility"]): r for r in C["rows"]}
    for r in A["rows"]:
        c = idx[(r["round"], r["utility"])]
        for k, v in r["est"].items():
            if k.split("|")[0] in ("calm", "calm_fitonly", "oa_renorm") and k in c["est"]:
                mxc = max(mxc, float(np.max(np.abs(np.array(v[0]) - np.array(c["est"][k][0]))))); nc += 1
print("group C: max abs diff", mxc, "over", nc)
json.dump({"max_abs_diff": mx, "entries": n, "max_abs_diff_C": mxc, "entries_C": nc}, open(os.path.join(P, "consistency.json"), "w"))
print("max abs diff", mx, "over", n, "estimates")
