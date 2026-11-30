"""Print a compact view of results/heldout/confirm.json and time_matched.json for writing (no computation)."""
import os, json
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
C = json.load(open(os.path.join(ROOT, "results", "heldout", "confirm.json")))["groups"]
for g, G in C.items():
    print(f"== group {g}: {G['n_feds']} federations")
    for key, h in sorted(G["head2head"].items()):
        print(f"  {key:22s} best={h['best_baseline']:9s} calm={h['calm']:.3f} base={h['base']:.3f} ratio={h['ratio']:.2f} CI=[{h['ci95'][0]:.2f},{h['ci95'][1]:.2f}] wins={h['wins']}/{h['n']} H1={h['H1']}")
    T = G["table"]
    for u in ("acc", "loss"):
        print(f"  -- {u} per-round | cumulative")
        names = sorted(set(k.split("|")[1] for k in T if k.startswith(u + "|")))
        for nm in names:
            row = []
            for bf in (0, 3, 5, 10, 20):
                e = T.get(f"{u}|{nm}|{bf}")
                if e:
                    row.append(f"{bf}n:{e['per_round_mean']:.3f}|{e['cum_mean']:.3f}")
            print(f"    {nm:14s} " + "  ".join(row))
TM = os.path.join(ROOT, "results", "heldout", "time_matched.json")
if os.path.exists(TM):
    T = json.load(open(TM))
    for g in ("B", "C100"):
        if g in T:
            print(f"== time {g}")
            for nm, pts in T[g].items():
                print(f"  {nm:12s} " + " ".join(f"{t:.1f}s:{e:.3f}" for t, e in pts))
    print({k: v for k, v in T.items() if k not in ("B", "C100")})
