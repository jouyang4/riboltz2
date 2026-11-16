import os

import pandas as pd

SCORES = os.path.join("data", "benchmark", "benchmark_scores.csv")
TM_TABLE = os.path.join("data", "benchmark", "tm_scores_by_structure.csv")
CANDIDATES = os.path.join("data", "benchmark", "rcsb_candidates.csv")


def compute(out=None):
    s = pd.read_csv(SCORES)
    f = s[s["L_ref_target"] > 30]
    d = s["dockq"].dropna()
    c = pd.read_csv(CANDIDATES, keep_default_na=False)
    v = {
        "benchmark.n_candidates": int(((c["status"] == "saved") & (c["download_failed"].astype(str) != "True")).sum()),
        "benchmark.n_structures": len(s),
        "benchmark.n_structures.L_ref_gt_30": len(f),
        "benchmark.n_uniprot": int(pd.read_csv(TM_TABLE)["protein_id"].nunique()),
        "benchmark.tm_score.median": float(s["tm_score"].median()),
        "benchmark.tm_score.pct_ge_0.7": float(100 * (s["tm_score"] >= 0.7).mean()),
        "benchmark.tm_score.pct_ge_0.5": float(100 * (s["tm_score"] >= 0.5).mean()),
        "benchmark.ligand_rmsd.median.L_ref_gt_30": float(f["target_rmsd_lrmsd"].median()),
        "benchmark.irmsd.median": float(s["irmsd"].median()),
        "benchmark.fnat.median": float(s["fnat"].median()),
        "benchmark.dockq.median.L_ref_gt_30": float(f["dockq"].median()),
        "benchmark.dockq.pct_gt_0.23": float(100 * (d > 0.23).mean()),
        "benchmark.tm_score.median.L_ref_gt_30": float(f["tm_score"].median()),
    }
    if out:
        import figstyle
        import plot_distributions as pdist

        figstyle.set_outdir(out)
        D = figstyle.load(SCORES, exclude="d0floor")
        D = D[~D["excluded"]].copy()
        for name, metrics in (("fig1d", ("tm_score", "dockq")), ("figS1", ("fnat", "irmsd", "target_rmsd_lrmsd"))):
            fig, axes = figstyle.plt.subplots(len(metrics), 1, figsize=(3.6, 2.5 * len(metrics)))
            fig.subplots_adjust(hspace=0.42)
            for ax, m in zip(axes, metrics):
                pdist.panel(ax, D, m)
            figstyle.save(fig, name, formats=("png",))
    return v
