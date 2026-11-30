"""Data figures (redrawn 2026-11-30 following K-Dense scientific-visualization), from results/heldout/confirm.json and
results/heldout/time_matched.json (both written by code). Same data, estimators and axes as before; only the drawing changed.
Run with $SHARED/venv/bin/python.
- Object-oriented API, layout="constrained", figsize = final printed size (LNCS text width 4.8 in), no bbox_inches="tight".
- Okabe-Ito colours from _shared/figstyle.py (CALM #D55E00); every series has colour plus marker or line style.
- One sans-serif family (DejaVu Sans), all text >= 7 pt at printed size; log-log axes (declared in the axis labels).
- Vector PDF, TrueType (Type 42) fonts, opaque white background."""
import os, sys, json
sys.path.append("$SHARED")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import figstyle as fs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(ROOT, "manuscript", "figures"); os.makedirs(OUTD, exist_ok=True)
fs.set_style(base=7)
FS = 7  # printed font size (pt)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "mathtext.fontset": "dejavusans",
                     "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS,
                     "ytick.labelsize": FS, "legend.fontsize": FS, "axes.titlepad": 3,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
                     "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
                     "savefig.bbox": "standard", "savefig.facecolor": "white", "figure.facecolor": "white",
                     "pdf.fonttype": 42, "ps.fonttype": 42})
W = 4.8                       # LNCS \textwidth (122 mm)
H_BUDGET = 149.6 / 72         # printed height of the previous fig_budget (343.4x148.6 pt scaled to 345.8 pt)
H_TIME = 107.6 / 72           # printed height of the previous fig_time (383.1x119.2 pt scaled to 345.8 pt)
C = json.load(open(os.path.join(ROOT, "results", "heldout", "confirm.json")))["groups"]
# name: (legend label, colour, marker, line style, line width, z-order)
STY = {"calm": ("CALM", fs.OURS, "o", "-", 1.8, 5),
       "oa_renorm": ("OA (renorm.)", fs.BASE[4], "v", "--", 1.1, 3),
       "cv_old": ("OA-CV", fs.BASE[1], "s", "-", 1.0, 3),
       "mc_r": ("MC", fs.BASE[0], "^", "-", 1.0, 3),
       "kernel": ("KernelSHAP", fs.BASE[2], "D", "-", 1.0, 3),
       "regmc": ("Reg-MC", fs.BASE[3], "x", "-", 1.0, 3),
       "owen_r": ("Owen", fs.BASE[5], "P", "-", 1.0, 2.9)}
STYB = {"calm": STY["calm"], "calm_fitonly": ("CALM fit only", fs.OURS, None, ":", 1.3, 4)}
STYB.update({k: v for k, v in STY.items() if k != "calm"})
TITLE = {"A": "10 clients, small models", "B": "10 clients, ResNet-18", "C": "50–100 clients"}
YT = (0.1, 0.2, 0.5, 1, 2, 5, 10)
def MK(mk):  # plain markers: a white outline was tried and made the thin triangle/plus markers too small
    return dict(ms=3.3)
HALO = [pe.withStroke(linewidth=2.3, foreground="white")]
fmt = FuncFormatter(lambda v, _: f"{v:g}")


def series(g, name, u="acc", metric="per_round_mean"):
    T = C[g]["table"]
    if name in ("oa_renorm", "calm_fitonly"):
        v = T.get(f"{u}|{name}|0")
        return [3, 20], [v[metric]] * 2 if v else None
    xs, ys = [], []
    for bf in (3, 5, 10, 20):
        v = T.get(f"{u}|{name}|{bf}")
        if v:
            xs.append(bf); ys.append(v[metric])
    return xs, ys


def log_axes(ax, xt, yt):
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(xt)); ax.xaxis.set_major_formatter(fmt); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(FixedLocator(yt)); ax.yaxis.set_major_formatter(fmt); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", color=fs.LIGHT, lw=0.5); ax.grid(False, which="minor")


# ---- Fig. 3 (main paper): error versus budget, three groups, shared log y-axis
FB = 8  # Fig. 1 keeps the 8 pt text set in review round 4
SIZES = ("font.size", "axes.titlesize", "axes.labelsize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize")
plt.rcParams.update({k: FB for k in SIZES})
fig, axes = plt.subplots(1, 3, figsize=(W, H_BUDGET), sharey=True, layout="constrained")
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.04, hspace=0.0)
ymin, ymax = 1e9, 0
for ax, g in zip(axes, ("A", "B", "C")):
    for name, (lab, col, mk, ls, lw, z) in STYB.items():
        xs, ys = series(g, name)
        if ys is None or not xs:
            continue
        if name in ("oa_renorm", "calm_fitonly"):
            mk = None  # constant reference lines: style only, no budget markers
        # group C only: CALM fit only lies within 7% of CALM, so it is drawn above CALM with a white halo
        top = name == "calm_fitonly" and g == "C"
        ax.plot(xs, ys, color=col, marker=mk, lw=lw, ls=ls, label=lab, zorder=6 if top else (4 if name == "calm_fitonly" else z),
                **MK(mk), path_effects=HALO if top else None)
        ymin, ymax = min(ymin, *ys), max(ymax, *ys)
    if g == "C":  # same CALM points again, markers only, so the halo does not split them
        xs, ys = series(g, "calm")
        ax.plot(xs, ys, color=fs.OURS, marker="o", ls="none", zorder=7, **MK("o"))
    ax.set_title(TITLE[g])
    log_axes(ax, [3, 5, 10, 20], YT)
    ax.set_xlim(2.75, 21.8)
for ax in axes:
    ax.set_ylim(ymin / 1.25, ymax * 1.25)
axes[0].set_ylabel("per-round rel. error (log)")
fig.supxlabel("evaluations per client, $B/n$ (log)", fontsize=FB)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="outside upper center", ncol=4, frameon=False, columnspacing=1.2, handlelength=2.2,
           handletextpad=0.5, borderaxespad=0.1, labelspacing=0.3)
fig.savefig(os.path.join(OUTD, "fig_budget.pdf")); plt.close(fig)

# ---- Fig. S1 (supplement): error versus measured server time
plt.rcParams.update({k: FS for k in SIZES})
TMF = os.path.join(ROOT, "results", "heldout", "time_matched.json")
if os.path.exists(TMF):
    TM = json.load(open(TMF))
    fig, axes = plt.subplots(1, 2, figsize=(W, H_TIME), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.06, hspace=0.0)
    for ax, key, ttl in zip(axes, ("B", "C100"), ("10 clients, ResNet-18", "100 clients, MLP/CNN")):
        if key not in TM:
            continue
        lo, hi = 1e9, 0
        for name, (lab, col, mk, ls, lw, z) in STY.items():
            pts = TM[key].get(name)
            if not pts:
                continue
            t, e = zip(*sorted(pts))
            ax.plot(t, e, color=col, marker=mk, lw=lw, ls="none" if len(t) == 1 else "-", label=lab, zorder=z, **MK(mk))  # single point: marker only
            lo, hi = min(lo, *e), max(hi, *e)
        ax.set_title(ttl)
        log_axes(ax, [2, 5, 10, 20] if key == "B" else [0.5, 1, 2, 5], YT)
        ax.set_ylim(min(lo / 1.35, 0.085), hi * 1.35)  # keep the 0.1 tick labelled below CALM
        ax.set_xlim(*((1.35, 28) if key == "B" else (0.29, 5.4)))  # all data and all labelled ticks inside, with margin
        ax.set_xlabel("server time per round, s (log)")
    axes[0].set_ylabel("per-round rel. error (log)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=7, frameon=False, columnspacing=0.9, handlelength=1.6,
               handletextpad=0.35, borderaxespad=0.1)
    fig.savefig(os.path.join(OUTD, "fig_time.pdf")); plt.close(fig)
print("figures written")
