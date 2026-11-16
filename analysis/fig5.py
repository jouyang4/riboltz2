import math
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, r2_score, roc_auc_score, roc_curve

D = os.path.join("data", "confidence_models")
CLASSIFIER = os.path.join(D, "classifier_out_of_fold_predictions.csv")
REGRESSOR = os.path.join(D, "regressor_out_of_fold_predictions.csv")
GROUPED = os.path.join(D, "v7_oof_predictions.csv")
IMPORTANCE = os.path.join(D, "permutation_importance.csv")
LEARNING = os.path.join(D, "learning_curve.csv")
RANKER = os.path.join("data", "ppi", "full54_benchmark_v15.csv")
PAIRWISE = os.path.join("data", "ppi", "pairwise_screen_asrun_notebook_values.csv")
THRESHOLD = 0.5


def top_fraction_precision(y, s, frac=0.02):
    k = int(math.ceil(frac * len(y)))
    return float(np.asarray(y)[np.argsort(-np.asarray(s))[:k]].mean())


def compute(out=None):
    c, r, g = pd.read_csv(CLASSIFIER), pd.read_csv(REGRESSOR), pd.read_csv(GROUPED)
    tn, fp, fn, tp = confusion_matrix(c["label"], c["oof_proba"] >= THRESHOLD).ravel()
    src = r["label_source"].value_counts()
    v = {
        "fig5b.n_structures": len(r),
        "fig5b.n_positives": int(src["pred_pos"]),
        "fig5b.n_easy_negatives": int(src["true_neg"]),
        "fig5b.n_hard_negatives": int(src["pred_hardneg"]),
        "fig5c.true_positives": int(tp),
        "fig5c.true_negatives": int(tn),
        "fig5c.false_positives": int(fp),
        "fig5c.false_negatives": int(fn),
        "fig5d.auroc": float(roc_auc_score(c["label"], c["oof_proba"])),
        "fig5d.auprc": float(average_precision_score(c["label"], c["oof_proba"])),
        "fig5e.r2": float(r2_score(r["tm_target"], r["oof_pred"])),
        "fig5e.spearman": float(spearmanr(r["tm_target"], r["oof_pred"])[0]),
        "fig5e.pearson": float(pearsonr(r["tm_target"], r["oof_pred"])[0]),
        "methods.classifier.n_groups": int(g["cv_group_key"].nunique()),
        "methods.classifier.auroc": float(roc_auc_score(g["label"], g["oof_score_all"])),
        "methods.classifier.auprc": float(average_precision_score(g["label"], g["oof_score_all"])),
        "methods.classifier.precision_top_2pct": top_fraction_precision(g["label"], g["oof_score_all"]),
        "methods.classifier_top10.auroc": float(roc_auc_score(g["label"], g["oof_score_top10"])),
        "methods.classifier_top10.auprc": float(average_precision_score(g["label"], g["oof_score_top10"])),
        "methods.regressor.n_zero": int((r["tm_target"] == 0).sum()),
        "methods.regressor.n_between_0_and_0.4": int(((r["tm_target"] > 0) & (r["tm_target"] < 0.4)).sum()),
        "methods.regressor.n_ge_0.4": int((r["tm_target"] >= 0.4).sum()),
    }
    b = pd.read_csv(RANKER, encoding="utf-8-sig")
    h = b[(b["mode"] == "heldout") & (b["pool"] == "pool54") & (b["orient"] == "prod_rp_first")]
    v["fig5a.ranker.n_queries"] = len(h)
    v["fig5a.ranker.n_candidates"] = int(h["n_candidates"].max())
    for k in (1, 3, 5, 10):
        v["fig5a.ranker.pct_top_%d" % k] = float(100 * h["hits_at_%d" % k].astype(float).mean())
    p = pd.read_csv(PAIRWISE).set_index("key")["value"].astype(float)
    for key in ("n_baits", "n_records", "n_pos", "n_neg", "n_features", "pooled_roc_auc", "pooled_auprc", "threshold_recall90", "threshold_recall95"):
        v["methods.pairwise.%s" % key] = float(p[key])
    if out:
        figures(out, c, r)
    return v


def figures(out, c, r):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pos, neg = c[c["label"] == 1]["oof_proba"], c[c["label"] == 0]["oof_proba"]
    fig, ax = plt.subplots(2, 1, figsize=(4.2, 7.6))
    bins = np.linspace(0, 1, 21)
    ax[0].hist(neg, bins=bins, density=True, alpha=0.6, color="salmon", label="Neg (n=%d)" % len(neg))
    ax[0].hist(pos, bins=bins, density=True, alpha=0.6, color="steelblue", label="Pos (n=%d)" % len(pos))
    ax[0].axvline(THRESHOLD, color="k", ls="--", lw=0.8, label="t=%.2f" % THRESHOLD)
    ax[0].set_xlabel("Predicted prob")
    ax[0].set_ylabel("Density")
    ax[0].legend(fontsize=7)
    cm = confusion_matrix(c["label"], c["oof_proba"] >= THRESHOLD).T
    ax[1].imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax[1].text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "steelblue")
    ax[1].set_xticks([0, 1], ["N", "P"])
    ax[1].set_yticks([0, 1], ["N", "P"])
    ax[1].set_xlabel("True")
    ax[1].set_ylabel("Predicted")
    fig.savefig(os.path.join(out, "fig5c.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(2, 1, figsize=(4.2, 7.6))
    pr, rc, _ = precision_recall_curve(c["label"], c["oof_proba"])
    ax[0].plot(rc, pr, lw=1, label="AUPRC=%.3f" % average_precision_score(c["label"], c["oof_proba"]))
    ax[0].set_xlabel("Recall")
    ax[0].set_ylabel("Precision")
    ax[0].legend(fontsize=7)
    fpr, tpr, _ = roc_curve(c["label"], c["oof_proba"])
    ax[1].plot(fpr, tpr, lw=1, label="AUROC=%.3f" % roc_auc_score(c["label"], c["oof_proba"]))
    ax[1].plot([0, 1], [0, 1], color="grey", ls="--", lw=0.6)
    ax[1].set_xlabel("FPR")
    ax[1].set_ylabel("TPR")
    ax[1].legend(fontsize=7)
    fig.savefig(os.path.join(out, "fig5d.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    col = np.where(r["tm_target"] >= 0.4, "steelblue", "salmon")
    ax.scatter(r["tm_target"], r["oof_pred"], s=2, c=col)
    ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=0.6)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("R²=%+.3f  ρ=%+.3f" % (r2_score(r["tm_target"], r["oof_pred"]), spearmanr(r["tm_target"], r["oof_pred"])[0]), fontsize=9)
    fig.savefig(os.path.join(out, "fig5e.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    imp = pd.read_csv(IMPORTANCE)
    models = list(dict.fromkeys(imp["model"]))
    fig, ax = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.6))
    for a, m in zip(np.atleast_1d(ax), models):
        d = imp[imp["model"] == m].sort_values("permutation_importance")
        a.barh(d["label"], d["permutation_importance"], color=["steelblue" if f == "Rosetta" else "coral" for f in d["family"]])
        a.tick_params(labelsize=6)
        a.set_xlabel("permutation importance")
    fig.savefig(os.path.join(out, "figS3a.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    lc = pd.read_csv(LEARNING)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for a, m, lab in zip(ax, ("classifier", "regressor"), ("validation AUROC", "validation R²")):
        d = lc[lc["model"] == m]
        a.plot(d["train_size"], d["validation_score"], marker="o", ms=4)
        a.set_xlabel("training set size")
        a.set_ylabel(lab)
    fig.savefig(os.path.join(out, "figS3b.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ft, mp = calibration_curve(c["label"], c["oof_proba"], n_bins=8, strategy="quantile")
    ax[0].plot(mp, ft, marker="o", ms=3, color="coral")
    ax[0].plot([0, 1], [0, 1], color="grey", ls="--", lw=0.6)
    ax[0].set_xlabel("Predicted prob")
    ax[0].set_ylabel("True freq")
    b = np.minimum((r["tm_target"] * 10).astype(int), 9)
    s = r.groupby(b).agg(x=("tm_target", "mean"), y=("oof_pred", "mean"), e=("oof_pred", "std"))
    ax[1].errorbar(s["x"], s["y"], yerr=s["e"], marker="o", ms=3, color="coral")
    ax[1].plot([0, 1], [0, 1], color="grey", ls="--", lw=0.6)
    ax[1].set_xlabel("True TM bin mean")
    ax[1].set_ylabel("Predicted TM bin mean")
    fig.savefig(os.path.join(out, "figS3c.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
