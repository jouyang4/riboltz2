from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CUTOFFS_A = np.array([3.0, 4.0, 5.0])
X_LABELS = ["3", "4", "5"]
WT_COUNTS = np.array([0, 6, 22], dtype=float)
MUT5X_COUNTS = np.array([0, 0, 3], dtype=float)
WT_CI_LOW = np.array([0, 6, 23], dtype=float)
WT_CI_HIGH = np.array([5, 26, 51], dtype=float)
MUT5X_CI_LOW = np.array([0, 0, 3], dtype=float)
MUT5X_CI_HIGH = np.array([3, 15, 31], dtype=float)
CAPTION_STATS = [(3.0, 0, 0, 0, (-2, 4), 0.7156), (4.0, 6, 0, 6, (-3, 23), 0.14), (5.0, 22, 3, 19, (0, 42), 0.0508)]
WT_FILL = "#B9C0C7"
WT_EDGE = "#555B63"
MUT_FILL = "#B76A74"
MUT_EDGE = "#7D434C"
GRID = "#E8E8E8"
TEXT = "#222222"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.6, "axes.labelsize": 8.2, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.6, "ytick.major.size": 2.6, "savefig.dpi": 600, "figure.dpi": 180, "pdf.fonttype": 42, "ps.fonttype": 42})


def asymmetric_yerr(counts: np.ndarray, ci_low: np.ndarray, ci_high: np.ndarray) -> np.ndarray:
    lower = np.maximum(0.0, counts - ci_low)
    upper = np.maximum(0.0, ci_high - counts)
    return np.vstack([lower, upper])


def make_bar_figure(outdir: Path, stem: str, show_legend: bool = True, show_counts: bool = True, data: dict | None = None) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(3.45, 2.35), constrained_layout=True, facecolor="white")
    ax.set_facecolor("white")
    x = np.arange(len(CUTOFFS_A))
    width = 0.3
    d = data or {"wt": (WT_COUNTS, WT_CI_LOW, WT_CI_HIGH), "mut": (MUT5X_COUNTS, MUT5X_CI_LOW, MUT5X_CI_HIGH)}
    groups = [{"label": "WT", "counts": d["wt"][0], "ci_low": d["wt"][1], "ci_high": d["wt"][2], "fill": WT_FILL, "edge": WT_EDGE, "offset": -width / 2}, {"label": "Triple-LPXL mutant", "counts": d["mut"][0], "ci_low": d["mut"][1], "ci_high": d["mut"][2], "fill": MUT_FILL, "edge": MUT_EDGE, "offset": width / 2}]
    for group in groups:
        xpos = x + group["offset"]
        counts = group["counts"]
        ax.bar(xpos, counts, width=width * 0.92, color=group["fill"], edgecolor=group["edge"], linewidth=0.7, zorder=2, label=group["label"])
        ax.errorbar(xpos, counts, yerr=asymmetric_yerr(counts, group["ci_low"], group["ci_high"]), fmt="none", ecolor=group["edge"], elinewidth=0.75, capsize=1.8, capthick=0.75, zorder=3)
        if show_counts:
            for xi, yi in zip(xpos, counts):
                if yi > 0:
                    ax.text(xi, yi + 0.8, f"{int(yi)}", ha="center", va="bottom", fontsize=6.8, color=group["edge"])
    ax.set_xticks(x, X_LABELS)
    ax.set_xlabel("Contact cutoff (Å)")
    ax.set_ylabel("100% reproducible\ninterface residues")
    ax.set_ylim(0, 54)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_xlim(-0.52, len(CUTOFFS_A) - 0.48)
    ax.grid(axis="y", color=GRID, linewidth=0.42)
    ax.set_axisbelow(True)
    if show_legend:
        ax.legend(frameon=False, loc="upper left", fontsize=7.6, handlelength=0.9, borderpad=0.0, labelspacing=0.3)
    fig.savefig(outdir / f"{stem}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(outdir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(outdir: str = "reproduced/figures") -> None:
    out = Path(outdir)
    make_bar_figure(out, "hel2_fig2g_hardcoded", show_legend=True, show_counts=True)
    make_bar_figure(out, "hel2_fig2g_hardcoded_nolabel", show_legend=False, show_counts=False)
    print("out=%s" % out)


if __name__ == "__main__":
    main(*sys.argv[1:2])
