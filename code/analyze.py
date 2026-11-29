"""Metrics from results/offline/*.npz -> results/summary/<group>.json
Usage: python analyze.py <group-name> <glob pattern for offline npz>"""
import sys, os, glob, json, numpy as np
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["mc", "anti", "tmc", "gtg", "gtg01", "kernel", "cv", "cv_anti", "cv_beta", "loo", "oa"]
BAD = ("noisy", "freerider")


def auroc(scores, labels):
    pos = scores[labels == 1]; neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))


def file_metrics(path):
    d = np.load(path, allow_pickle=False)
    ex = d["exact"]; T, n = ex.shape; cum = ex.sum(0)
    # round 2: gain in float64 from the stored utility table (d["gain"] was saved as a float32 difference,
    # which added a spurious ~3e-8 to every efficiency gap)
    V64 = d["vtab"].astype(np.float64); gain = V64[:, -1] - V64[:, 0]
    kind = d["kind"]; lab = np.array([k in BAD for k in kind]).astype(int)
    out = {"n": int(n), "T": int(T), "exact_cum": cum.tolist(), "kind": kind.tolist(),
           "auroc_exact": auroc(-cum, lab), "budgets": d["budgets"].tolist(), "sing_gap": float(d["sing_gap"])}
    nz = np.linalg.norm(ex, axis=1) > 1e-12
    # surrogate quality
    out["corr_s_v_round"] = float(np.mean([np.corrcoef(d["stab"][t], d["vtab"][t])[0, 1] for t in range(T)]))
    out["max_abs_resid"] = float(np.max(np.abs(d["stab"] - d["vtab"])))
    out["mean_abs_resid"] = float(np.mean(np.abs(d["stab"] - d["vtab"])))
    for nm in NAMES:
        est = d["est_" + nm]; cnt = d["cnt_" + nm]  # (B, R, T, n)
        ce = est.sum(2)  # (B, R, n)
        rel = np.linalg.norm(ce - cum, axis=-1) / np.linalg.norm(cum)
        pr = np.linalg.norm(est - ex, axis=-1)[:, :, nz] / np.linalg.norm(ex[nz], axis=-1)
        sp = np.array([[spearmanr(ce[b, r], cum)[0] for r in range(ce.shape[1])] for b in range(ce.shape[0])])
        eff = np.abs(est.sum(-1) - gain).max(-1)  # (B, R)
        au = np.array([[auroc(-ce[b, r], lab) for r in range(ce.shape[1])] for b in range(ce.shape[0])])
        out[nm] = {"relerr_cum": rel.tolist(), "relerr_round": pr.mean(-1).tolist(), "spearman": sp.tolist(),
                   "effgap_max": eff.tolist(), "count": cnt.mean(-1).tolist(), "auroc": au.tolist()}
    return out


if __name__ == "__main__":
    group, pat = sys.argv[1], sys.argv[2]
    files = sorted(glob.glob(os.path.join(ROOT, "results", "offline", pat)))
    res = {os.path.basename(f)[:-4]: file_metrics(f) for f in files}
    os.makedirs(os.path.join(ROOT, "results", "summary"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "results", "summary", group + ".json"), "w"))
    # brief table: mean over files and reps
    for util in ("acc", "loss"):
        keys = [k for k in res if k.endswith("_" + util)]
        if not keys:
            continue
        B = res[keys[0]]["budgets"]
        print(f"== {group} {util}: {len(keys)} games; relerr_cum (mean over games of mean over reps) per budget {B}")
        for nm in NAMES:
            m = np.array([np.mean(res[k][nm]["relerr_cum"], axis=1) for k in keys])  # (games, B)
            c = np.array([np.mean(res[k][nm]["count"], axis=1) for k in keys])
            a = np.array([np.nanmean(res[k][nm]["auroc"], axis=1) for k in keys])
            s = np.array([np.mean(res[k][nm]["spearman"], axis=1) for k in keys])
            print(f"  {nm:8s} err " + " ".join(f"{x:.3f}" for x in m.mean(0)) + " | cnt " + " ".join(f"{x:.0f}" for x in c.mean(0))
                  + " | rho " + " ".join(f"{x:.2f}" for x in s.mean(0)) + " | auroc " + " ".join(f"{x:.2f}" for x in a.mean(0)))
        print("  exact auroc", np.nanmean([res[k]["auroc_exact"] for k in keys]),
              " corr(s,v) per round", np.mean([res[k]["corr_s_v_round"] for k in keys]))
