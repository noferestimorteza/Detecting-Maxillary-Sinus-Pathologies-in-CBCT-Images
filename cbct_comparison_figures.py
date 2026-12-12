"""
Two comparison figures, drawn from the saved prediction files (nothing is retrained):

1. fig_vlm_vs_cnn      zero-shot VLMs (MedGemma, Qwen, ...) versus the best trained CNNs:
                       accuracy, sensitivity, specificity, balanced accuracy and MCC, each with a
                       95% bootstrap CI, with the chance / majority-class lines drawn in.
2. fig_both_vs_all     every CNN model scored on ALL test images and on the images showing BOTH
                       sinuses only: AUC, accuracy, sensitivity and specificity with 95% CIs.

Reads (from ./results):
    <model>_test_predictions.csv        CNN models (thresholds from cbct_statistics.py)
    *_zeroshot_predictions.csv          zero-shot VLMs
Saves in ./figures (PNG 300 dpi + PDF) and ./results (values_*.csv with every plotted number).

Run from the folder that contains the results folder:   python cbct_comparison_figures.py
Needs: numpy, pandas, scipy, matplotlib, and cbct_statistics.py in the same folder.
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from scipy.stats import rankdata

from cbct_statistics import MODELS, counts, metrics_from_counts

# ============================== SETTINGS ====================================
RESULTS_DIR = "results"
FIG_DIR = "figures"
DPI = 300
N_BOOT = 2000
SEED = 42
BEST_CNNS = ["resnet50_only", "vgg16_only"]     # trained models shown next to the VLMs
SUBSETS = [("all", None, "All test images"),    # (name, visibility filter, legend text)
           ("both", "both", "Both sinuses only")]
# ============================================================================

CNN_LABELS = {"vgg16": "VGG16", "resnet50": "ResNet50", "densenet121": "DenseNet121",
              "efficientnetb0": "EfficientNetB0", "whitearearatio": "Ratio only"}
VLM_LABELS = {"medgemma-4b-it": "MedGemma-4B", "qwen3-vl-8b-instruct": "Qwen3-VL-8B"}
COL_CNN, COL_VLM = "#0072B2", "#D55E00"
SUBSET_COLORS = ["#4D4D4D", "#009E73", "#E69F00", "#CC79A7"]

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42})


def fast_auc(y, s):
    """AUC-ROC via ranks (Mann-Whitney); ties get average ranks."""
    y = np.asarray(y)
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def label_metrics(y, pred):
    """y, pred: 2-D arrays (rows = resamples).
    Columns: accuracy, precision, recall, specificity, F1, balanced accuracy, MCC."""
    c = counts(y, pred)
    acc, prec, rec, spec, f1 = metrics_from_counts(*c)
    tp, tn, fp, fn = [np.asarray(v, dtype=float) for v in c]
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(tp * tn - fp * fn, den, out=np.zeros_like(den), where=den > 0)
    return np.vstack([acc, prec, rec, spec, f1, (rec + spec) / 2, mcc]).T


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {FIG_DIR}/{name}.png and .pdf")


def cnn_label(tag):
    if tag.startswith("whitearearatio"):
        return "Ratio only"
    stem, kind = tag.rsplit("_", 1)
    return CNN_LABELS.get(stem, stem) + (" + ratio" if kind == "feature" else "")


def boot_label(y, pred):
    """Point value and 95% CI of [acc, prec, rec, spec, f1, bal_acc, mcc]."""
    n = len(y)
    point = label_metrics(y[None, :], pred[None, :])[0]
    idx = np.random.RandomState(SEED).randint(0, n, size=(N_BOOT, n))
    b = label_metrics(y[idx], pred[idx])
    return point, np.percentile(b, 2.5, axis=0), np.percentile(b, 97.5, axis=0)


def boot_auc(y, s):
    n = len(y)
    point = fast_auc(y, s)
    idx = np.random.RandomState(SEED).randint(0, n, size=(N_BOOT, n))
    b = np.array([fast_auc(y[i], s[i]) for i in idx])
    return point, np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5)


def load_cnn(tag, vis=None):
    d = pd.read_csv(os.path.join(RESULTS_DIR, f"{tag}_test_predictions.csv"))
    if vis:
        d = d[d["vis"] == vis]
    return d["label"].values.astype(int), d["prob"].values.astype(float), MODELS[tag][2]


# ---------------------------------------------------------------------------------------
# Figure 1: VLM versus best CNN
# ---------------------------------------------------------------------------------------
def fig_vlm_vs_cnn():
    entries = []
    for tag in BEST_CNNS:
        f = os.path.join(RESULTS_DIR, f"{tag}_test_predictions.csv")
        if os.path.exists(f):
            y, prob, thr = load_cnn(tag)
            entries.append((cnn_label(tag) + " (trained)", COL_CNN, y, (prob >= thr).astype(int)))
    for f in sorted(glob.glob(os.path.join(RESULTS_DIR, "*_zeroshot_predictions.csv"))):
        stem = os.path.basename(f).replace("_zeroshot_predictions.csv", "")
        d = pd.read_csv(f)
        d = d[d["pred"].notna()]
        entries.append((VLM_LABELS.get(stem, stem) + " (zero-shot)", COL_VLM,
                        d["label"].values.astype(int), d["pred"].values.astype(int)))
    if len(entries) < 2 or not any(e[1] == COL_VLM for e in entries):
        print("  (VLM figure skipped: need at least one VLM file and one CNN file)")
        return

    panels = [("Accuracy", 0), ("Sensitivity", 2), ("Specificity", 3),
              ("Balanced accuracy", 5), ("MCC", 6)]
    rows = []
    fig, axes = plt.subplots(1, 5, figsize=(13, 0.55 * len(entries) + 2.4), sharey=True)
    ypos = np.arange(len(entries))[::-1]
    for (name, col, y, pred), yi in zip(entries, ypos):
        point, lo, hi = boot_label(y, pred)
        for ax, (title, j) in zip(axes, panels):
            ax.errorbar(point[j], yi, xerr=[[point[j] - lo[j]], [hi[j] - point[j]]], fmt="o", ms=6,
                        capsize=3, lw=1.3, color=col)
        rows.append({"Model": name, "Images": len(y),
                     **{t: point[j] for t, j in panels},
                     **{t + " CI low": lo[j] for t, j in panels},
                     **{t + " CI high": hi[j] for t, j in panels}})
    base = max(entries[0][2].mean(), 1 - entries[0][2].mean())      # majority-class accuracy
    for ax, (title, j) in zip(axes, panels):
        ax.set_title(title)
        ax.xaxis.grid(True, lw=0.4, alpha=0.5)
        ax.set_axisbelow(True)
        if title == "MCC":
            ax.set_xlim(-0.2, 1.0)
            ax.axvline(0, color="black", ls="--", lw=0.9)
        else:
            ax.set_xlim(0, 1.0)
        if title == "Balanced accuracy":
            ax.axvline(0.5, color="black", ls="--", lw=0.9)
        if title == "Accuracy":
            ax.axvline(base, color="black", ls="--", lw=0.9)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([e[0] for e in entries])
    handles = [Line2D([0], [0], marker="o", color=COL_CNN, lw=1.3, label="Trained CNN"),
               Line2D([0], [0], marker="o", color=COL_VLM, lw=1.3, label="Zero-shot VLM"),
               Line2D([0], [0], color="black", ls="--", lw=0.9,
                      label="Chance (balanced accuracy 0.5, MCC 0) / majority-class accuracy")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    sizes = ", ".join(f"{e[0].split(' (')[0]}: n = {len(e[2])}" for e in entries)
    fig.suptitle("Zero-shot VLMs versus trained CNNs (95% bootstrap CI)", y=1.0, fontsize=10)
    fig.text(0.5, -0.09, f"Images per model: {sizes}. CNNs use their validation-tuned threshold.",
             ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    save(fig, "fig_vlm_vs_cnn")
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "values_vlm_vs_cnn.csv"), index=False)


# ---------------------------------------------------------------------------------------
# Figure 2: both-sinus images versus all images
# ---------------------------------------------------------------------------------------
def fig_both_vs_all():
    tags = [t for t in MODELS if os.path.exists(os.path.join(RESULTS_DIR, f"{t}_test_predictions.csv"))]
    if not tags:
        print("  (subset figure skipped: no CNN prediction files)")
        return
    panels = [("AUC-ROC", None), ("Accuracy", 0), ("Sensitivity", 2), ("Specificity", 3)]
    vals = {}                                   # (tag, subset) -> {metric: (point, lo, hi)}
    sizes = {}
    for tag in tags:
        for name, vis, _ in SUBSETS:
            y, prob, thr = load_cnn(tag, vis)
            sizes[name] = len(y)
            pred = (prob >= thr).astype(int)
            point, lo, hi = boot_label(y, pred)
            res = {t: (point[j], lo[j], hi[j]) for t, j in panels if j is not None}
            res["AUC-ROC"] = boot_auc(y, prob)
            vals[(tag, name)] = res

    order = sorted(tags, key=lambda t: vals[(t, SUBSETS[0][0])]["AUC-ROC"][0])    # best on top
    k = len(SUBSETS)
    offs = np.linspace(-0.18, 0.18, k) if k > 1 else [0.0]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 0.55 * len(order) + 2.3), sharey=True)
    for ti, tag in enumerate(order):
        for si, (name, _, _) in enumerate(SUBSETS):
            for ax, (title, _) in zip(axes, panels):
                p, lo, hi = vals[(tag, name)][title]
                ax.errorbar(p, ti + offs[si], xerr=[[max(p - lo, 0)], [max(hi - p, 0)]], fmt="o", ms=5,
                            capsize=2.5, lw=1.2, color=SUBSET_COLORS[si])
    lows = [vals[k_][t][1] for k_ in vals for t, _ in panels]
    xmin = max(0.0, np.floor((min(lows) - 0.02) * 20) / 20)
    for ax, (title, _) in zip(axes, panels):
        ax.set_title(title)
        ax.set_xlim(xmin, 1.0)
        ax.xaxis.grid(True, lw=0.4, alpha=0.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([cnn_label(t) for t in order])
    handles = [Line2D([0], [0], marker="o", color=SUBSET_COLORS[i], lw=1.2,
                      label=f"{text} (n = {sizes[name]})") for i, (name, _, text) in enumerate(SUBSETS)]
    fig.legend(handles=handles, loc="lower center", ncol=k, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Performance on all test images versus images showing both sinuses (95% bootstrap CI)",
                 y=1.0, fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    save(fig, "fig_both_vs_all")

    rows = []
    for tag in order:
        for name, _, text in SUBSETS:
            r = {"Row": MODELS[tag][0], "Model": cnn_label(tag), "Subset": text, "Images": sizes[name]}
            for t, _ in panels:
                p, lo, hi = vals[(tag, name)][t]
                r[t], r[t + " CI low"], r[t + " CI high"] = p, lo, hi
            rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "values_both_vs_all.csv"), index=False)


def main():
    print("Making comparison figures...")
    fig_vlm_vs_cnn()
    fig_both_vs_all()
    print("Done.")


if __name__ == "__main__":
    main()
