"""Data figures. Every plotted number is read from manuscript/numbers.tex (written by code/write_numbers.py).
Run with /home/zyc/auto/research/_shared/venv/bin/python. Fonts >= 7 pt at LNCS text width (12.2 cm = 4.8 in)."""
import os, sys
sys.path.append("/home/zyc/auto/research/_shared")  # append: _shared/numbers.py must not shadow the stdlib module
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, FuncFormatter
import figstyle as fs
from numbers_io import load, as_list, as_float

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUM = load(os.path.join(ROOT, "manuscript", "numbers.tex"))
OUTD = os.path.join(ROOT, "manuscript", "figures"); os.makedirs(OUTD, exist_ok=True)
fs.set_style(base=7)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
                     "mathtext.fontset": "dejavusans", "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7})
W = 4.8  # LNCS text width (12.2 cm)
DSN = {"mnist": "MNIST (CNN)", "fmnist": "Fashion-MNIST (MLP)", "cifar10": "CIFAR-10 (CNN)", "adult": "Adult (MLP)"}
MST = {"mc": ("MC", fs.BASE[0], "o"), "anti": ("Anti", fs.BASE[3], "v"), "tmc": ("TMC", fs.BASE[5], "s"),
       "gtg": ("GTG", fs.BASE[1], "^"), "kernel": ("Kernel", fs.BASE[2], "D"), "cv": ("CV-Shapley", fs.OURS, "o")}
OA_COL = fs.BASE[4]
fmt = FuncFormatter(lambda v, _: f"{v:g}")


def L(k):
    v = as_list(NUM.get(k)); assert v is not None and len(v) > 0, k; return v


def logy(ax, ticks):
    ax.set_yscale("log"); ax.yaxis.set_major_locator(FixedLocator(ticks)); ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.set_minor_formatter(NullFormatter())


def fig_budget(util="acc"):
    fig, axes = plt.subplots(1, 4, figsize=(W, 1.95), sharey=True)
    short = {"mnist": "MNIST", "fmnist": "Fashion-MNIST", "cifar10": "CIFAR-10", "adult": "Adult"}
    for ax, ds in zip(axes, ["mnist", "fmnist", "cifar10", "adult"]):
        for m, (lab, col, mk) in MST.items():
            x = L(f"fig_cnt_{util}_{ds}_{m}"); y = L(f"fig_{util}_{ds}_{m}")
            ax.plot(x, y, color=col, marker=mk, ms=2.6, lw=1.6 if m == "cv" else 0.9, label=lab, zorder=3 if m == "cv" else 2)
        ax.plot([as_float(NUM[f"fig_cnt_{util}_{ds}_oa"])], [as_float(NUM[f"fig_{util}_{ds}_oa"])], ls="none", marker="*", ms=7,
                color=OA_COL, label="OA", zorder=4)
        ax.set_xscale("log", base=2)
        ax.set_xticks([20, 80, 320]); ax.set_xticklabels(["20", "80", "320"])
        ax.xaxis.set_minor_locator(FixedLocator([10, 40, 160])); ax.xaxis.set_minor_formatter(NullFormatter())
        logy(ax, [0.01, 0.03, 0.1, 0.3, 1, 3])
        ax.set_title(short[ds], loc="left", fontsize=7)
        ax.set_xlabel("evaluations")
    axes[0].set_ylabel("relative error of $\\Phi$")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.08), handlelength=1.4, columnspacing=0.8, handletextpad=0.4)
    fig.tight_layout(w_pad=0.4)
    fs.save(fig, os.path.join(OUTD, f"fig_budget_{util}.pdf"))


def fig_why_scal():
    has100 = "fig_scal_100_cv" in NUM
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.95), gridspec_kw={"width_ratios": [1.05, 1, 1]})
    ax = axes[0]; dsl = ["mnist", "fmnist", "cifar10", "adult"]
    for util, col, off, lab in [("acc", fs.BASE[0], -0.13, "accuracy"), ("loss", fs.OURS, 0.13, "cross-entropy")]:
        q = np.array([L(f"fig_ratio_{util}_{ds}") for ds in dsl]); x = np.arange(4) + off
        ax.errorbar(x, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt="o", ms=3, color=col, capsize=1.5, lw=0.9, label=lab)
    ax.axhline(1.0, color=fs.GREY, lw=0.8, ls="--")
    ax.set_xticks(range(4)); ax.set_xticklabels(["MNIST", "FMNIST", "CIFAR", "Adult"], fontsize=7, rotation=25)
    ax.set_ylabel("range ratio"); ax.set_ylim(0, 1.1)
    ax.set_title("(a) residual / true", loc="left", fontsize=7)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.5), handlelength=1, borderaxespad=0.2, fontsize=7)
    for ax, n, tag in [(axes[1], 50, "(b) $n=50$"), (axes[2], 100, "(c) $n=100$")]:
        if n == 100 and not has100:
            ax.set_axis_off(); continue
        bud = L(f"fig_scal_{n}_budgets")
        for m, (lab, col, mk) in MST.items():
            ax.plot(L(f"fig_scal_{n}_{m}_cnt"), L(f"fig_scal_{n}_{m}"), color=col, marker=mk, ms=2.6, lw=1.6 if m == "cv" else 0.9,
                    label=lab, zorder=3 if m == "cv" else 2)
        ax.plot([as_float(NUM[f"fig_scal_{n}_oa_cnt"])], [as_float(NUM[f"fig_scal_{n}_oa"])], ls="none", marker="*", ms=7, color=OA_COL,
                label="OA", zorder=4)
        ax.set_xscale("log"); ax.set_xticks([int(bud[0]), int(bud[-1])]); ax.set_xticklabels([str(int(bud[0])), str(int(bud[-1]))])
        ax.xaxis.set_minor_locator(FixedLocator([int(b) for b in bud[1:-1]])); ax.xaxis.set_minor_formatter(NullFormatter())
        logy(ax, [0.1, 0.3, 1, 3]); ax.set_ylim(0.1, 5)  # KernelSHAP at B=2n lies above 5; its value is given in the caption
        ax.set_xlabel("evaluations"); ax.set_title(tag, loc="left", fontsize=7)
    axes[1].set_ylabel("relative error of $\\Phi$")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.08), handlelength=1.4, columnspacing=0.8, handletextpad=0.4)
    fig.tight_layout(w_pad=0.6)
    fs.save(fig, os.path.join(OUTD, "fig_why_scal.pdf"))


if __name__ == "__main__":
    fig_budget("acc"); fig_budget("loss")
    if "fig_scal_50_cv" in NUM:
        fig_why_scal()
    print("figures written to", OUTD)
