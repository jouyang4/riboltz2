import csv
import os
import sys
from itertools import combinations

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import mannwhitneyu

TABLE = os.path.join("data", "cue2", "cue2_distances_by_pose.csv")
LANE_CONDITION = {"WT": "RQC+ WT", "SMR/mRNA": "RQC+ bias", "W122/F152": "RQC+ eS10 clamp", "W122A": "RQC+ W122A"}
METRIC_COLUMN = {"mrna": "cat_Asite", "clamp": "f152_hi"}
ORDER = ["RQC+ WT", "RQC+ bias", "RQC+ W122A", "RQC+ eS10 clamp", "RQC- (Ub-eS7)"]
CUTOFF_REF = 6.0
BLUE, TEAL, PURPLE, RED = ("#4C6A8A", "#2A9D8F", "#6A4C93", "#D1495B")
FS_TICK, FS_LABEL, FS_TABLE, FS_STAR = (15, 17, 16, 18)
LW_WHISK, LW_BOX, LW_MED, LW_BRACKET, LW_REF = (1.6, 1.7, 3.2, 1.5, 1.4)
MS_MEAN, MEW_MEAN = (9.5, 1.8)
PT_SIZE, PT_LW = (34, 1.2)
MINUS = "−"
EMBEDDED_D_MRNA = {"WT": [6.51, 2.68, 2.41, 23.79, 9.64, 2.48, 12.93, 19.47, 5.64, 16.0, 7.77, 2.45, 5.73, 6.93, 21.89, 10.2, 9.1, 3.11, 38.53, 8.31], "SMR/mRNA": [3.6, 2.33, 2.9, 2.65, 3.36, 2.58, 11.21, 2.54, 2.55, 2.55, 2.41, 2.55, 2.45, 2.47, 3.1, 2.66, 2.55, 2.45, 2.53, 2.62], "W122/F152": [2.47, 3.34, 2.6, 3.52, 2.53, 10.81, 10.1, 8.87, 2.54, 12.43, 2.43, 4.0, 2.54, 6.04, 6.62, 2.97, 15.9, 2.52, 2.6, 6.52], "W122A": [5.52, 25.07, 5.09, 44.48, 12.43, 3.22, 25.84, 14.06, 29.69, 31.31, 22.6, 11.74, 2.78, 32.85, 6.09, 5.0, 3.02, 34.21, 4.18, 21.33]}
EMBEDDED_D_CLAMP = {"WT": [16.22, 10.98, 31.5, 22.52, 12.25, 60.74, 44.4, 58.63, 44.51, 72.23, 56.73, 25.15, 20.49, 11.17, 10.61, 21.42, 34.03, 16.8, 8.18, 10.01], "SMR/mRNA": [38.38, 4.0, 9.24, 5.19, 26.26, 4.19, 25.54, 2.76, 28.42, 49.38, 7.83, 5.25, 13.78, 6.75, 35.03, 34.62, 6.81, 22.13, 29.18, 22.51], "W122/F152": [4.11, 3.59, 3.76, 3.07, 3.05, 3.49, 4.0, 4.3, 4.81, 4.66, 3.62, 2.57, 4.0, 4.52, 4.71, 4.55, 4.71, 4.1, 4.0, 4.27], "W122A": [54.86, 56.33, 21.26, 43.38, 20.7, 55.46, 44.37, 44.42, 28.0, 43.5, 12.73, 42.54, 41.41, 39.76, 54.43, 56.42, 34.96, 17.79, 57.48, 39.16]}
N = 20
ROW_Y = [-0.095, -0.188]


def load_table(path=TABLE):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    by_condition = {}
    for r in rows:
        by_condition.setdefault(r["condition"], []).append(r)
    return rows, by_condition


def lanes_from_table(by_condition, column, decimals=None):
    out = {}
    for lane, cond in LANE_CONDITION.items():
        v = np.asarray([float(r[column]) for r in by_condition[cond]], float)
        out[lane] = np.round(v, decimals) if decimals is not None else v
    return out


def embedded():
    return ({k: np.asarray(v, float) for k, v in EMBEDDED_D_MRNA.items()}, {k: np.asarray(v, float) for k, v in EMBEDDED_D_CLAMP.items()})


def panels(d_mrna, d_clamp):
    return [dict(data=d_mrna, ylab="distance to mRNA (Å)", shown="W122/F152", trivial="SMR/mRNA", pot_color=PURPLE, margin=1.8, step=3.0), dict(data=d_clamp, ylab="distance to eS10 clamp (Å)", shown="SMR/mRNA", trivial="W122/F152", pot_color=TEAL, margin=3.0, step=5.0)]


def star(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    m = len(ps)
    out = np.empty(m)
    run = 0.0
    for i, idx in enumerate(o):
        run = max(run, ps[idx] * (m - i))
        out[idx] = min(run, 1.0)
    return out


def pairwise(data, lanes):
    pairs = list(combinations(lanes, 2))
    raw = [stats.ttest_ind(np.log10(data[a]), np.log10(data[b]), equal_var=False).pvalue for a, b in pairs]
    return ({p: h for p, h in zip(pairs, holm(raw))}, dict(zip(pairs, raw)))


def pairwise_mwu_holm10(data):
    pairs = list(combinations(ORDER, 2))
    raw = [mannwhitneyu(data[a], data[b], alternative="two-sided").pvalue for a, b in pairs]
    return ({p: h for p, h in zip(pairs, holm(raw))}, dict(zip(pairs, raw)))


def layout(sig, dtop, margin, step):
    sig = sorted(sig, key=lambda t: (t[1] - t[0], t[0]))
    levels, base, assign = ([], [], [])
    for i, j, p in sig:
        need = max((dtop[k] for k in range(i, j + 1))) + margin
        L = 0
        while True:
            if L >= len(levels):
                levels.append([])
                base.append(0.0)
            if all((not (i <= hj and li <= j) for li, hj in levels[L])):
                break
            L += 1
        levels[L].append((i, j))
        base[L] = max(base[L], need)
        assign.append((i, j, p, L))
    ly = []
    for L in range(len(base)):
        ly.append(base[L] if L == 0 else max(base[L], ly[L - 1] + step))
    return ([(i, j, p, ly[L]) for i, j, p, L in assign], ly[-1] + step if ly else 0.0)


def condition_table(ax, pot_label):
    rows = [("Cue2", ["WT", "WT", "W122A"]), ("potential", [MINUS, pot_label, MINUS])]
    tr = ax.get_xaxis_transform()
    for y, (lab, vals) in zip(ROW_Y, rows):
        ax.text(-0.035, y, lab, transform=ax.transAxes, ha="right", va="center", fontsize=FS_TABLE, color="#333", clip_on=False)
        for i, s in enumerate(vals):
            ax.text(i, y, s, transform=tr, ha="center", va="center", fontsize=FS_TABLE, color="#111", clip_on=False)


def panel(ax, spec):
    data, shown = (spec["data"], spec["shown"])
    lanes = ["WT", shown, "W122A"]
    colors = {"WT": BLUE, shown: spec["pot_color"], "W122A": RED}
    margin, step = (spec["margin"], spec["step"])
    rng = np.random.RandomState(0)
    dtop = {}
    for i, c in enumerate(lanes):
        v = data[c]
        cc = colors[c]
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        iqr = q3 - q1
        wl = v[v >= q1 - 1.5 * iqr].min()
        wh = v[v <= q3 + 1.5 * iqr].max()
        bx, bw = (i + 0.13, 0.11)
        ax.plot([bx, bx], [wl, q1], color=cc, lw=LW_WHISK, zorder=3)
        ax.plot([bx, bx], [q3, wh], color=cc, lw=LW_WHISK, zorder=3)
        for w in (wl, wh):
            ax.plot([bx - bw * 0.55, bx + bw * 0.55], [w, w], color=cc, lw=LW_WHISK, zorder=3)
        ax.add_patch(plt.Rectangle((bx - bw, q1), 2 * bw, q3 - q1, facecolor=cc, alpha=0.42, ec=cc, lw=LW_BOX, zorder=3))
        ax.plot([bx - bw, bx + bw], [med, med], color=cc, lw=LW_MED, zorder=4)
        ax.plot(bx, v.mean(), "D", mfc="white", mec=cc, ms=MS_MEAN, mew=MEW_MEAN, zorder=5)
        xs = i - 0.19 + (rng.rand(len(v)) - 0.5) * 0.19
        ax.scatter(xs, v, s=PT_SIZE, facecolors="none", edgecolors=cc, lw=PT_LW, alpha=0.85, zorder=4)
        dtop[i] = max(v.max(), wh)
    H, raw = pairwise(data, lanes)
    sig = [(min(lanes.index(a), lanes.index(b)), max(lanes.index(a), lanes.index(b)), h) for (a, b), h in H.items() if h < 0.05]
    placed, top = layout(sig, dtop, margin, step)
    tk = step * 0.26
    for i, j, p, y in placed:
        ax.plot([i, i, j, j], [y, y + tk, y + tk, y], color="#444", lw=LW_BRACKET)
        ax.text((i + j) / 2, y + tk, star(p), ha="center", va="bottom", fontsize=FS_STAR)
    ax.axhline(CUTOFF_REF, ls=":", color="#aaa", lw=LW_REF, zorder=1)
    ax.set_xticks(range(len(lanes)))
    ax.set_xticklabels([])
    ax.tick_params(axis="x", length=4, width=1.1, color="#999")
    ax.tick_params(axis="y", labelsize=FS_TICK, length=5, width=1.1)
    ax.set_xlim(-0.62, len(lanes) - 0.38)
    ax.set_ylim(0, max(top, max(dtop.values()) * 1.08) + step * 0.5)
    ax.spines[["top", "right"]].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(1.2)
    ax.set_ylabel(spec["ylab"], fontsize=FS_LABEL, labelpad=8)
    condition_table(ax, shown)
    return (lanes, H, raw)


def make_figure(d_mrna, d_clamp, stem):
    specs = panels(d_mrna, d_clamp)
    fig, ax = plt.subplots(1, 2, figsize=(11.2, 7.6))
    results = [panel(ax[k], spec) for k, spec in enumerate(specs)]
    fig.subplots_adjust(left=0.115, right=0.99, top=0.97, bottom=0.21, wspace=0.28)
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    for e in ("png", "pdf"):
        fig.savefig("%s.%s" % (stem, e), dpi=450, bbox_inches="tight")
    plt.close(fig)
    return specs, results


def main(stem=os.path.join("reproduced", "figures", "cue2_fig3f")):
    rows, by_condition = load_table()
    d_mrna, d_clamp = embedded()
    for name, emb, col in (("mrna", d_mrna, METRIC_COLUMN["mrna"]), ("clamp", d_clamp, METRIC_COLUMN["clamp"])):
        tab = lanes_from_table(by_condition, col)
        for lane in emb:
            assert len(emb[lane]) == N
            assert np.abs(emb[lane] - tab[lane]).max() <= 0.005 + 1e-09
    specs, results = make_figure(d_mrna, d_clamp, stem)
    for spec, (lanes, H, raw) in zip(specs, results):
        for (a, b), h in sorted(H.items(), key=lambda kv: kv[1]):
            print("panel=%s a=%s b=%s p_raw=%.4g p_holm=%.4g star=%s" % (spec["shown"], a, b, raw[a, b], h, star(h)))
    print("figure=%s.png" % stem)


if __name__ == "__main__":
    main(*sys.argv[1:2])
