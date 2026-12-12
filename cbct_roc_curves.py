"""
ROC curves for the CNN models, drawn from the saved prediction files (nothing is retrained).

Panel A: all test images.   Panel B: images showing both sinuses only.
  * one curve per model; colour = backbone, solid = image only, dashed = image + white area ratio,
    dotted grey = white area ratio alone
  * a dot on each curve marks the model's validation-tuned operating point (the threshold used
    for the accuracy / sensitivity / specificity tables)
  * the zero-shot VLMs appear as single diamonds (they return labels, not scores, so they have no
    curve); they are drawn from their own image sample, see the note under the figure
  * an inset zooms into the top-left corner, where the best models overlap

Reads (from ./results):
    <model>_test_predictions.csv        CNN models (thresholds from cbct_statistics.py)
    *_zeroshot_predictions.csv          zero-shot VLMs (optional)
Saves: figures/fig_roc.png and .pdf, and results/values_roc.csv (AUC with 95% bootstrap CI).

Run from the folder that contains the results folder:   python cbct_roc_curves.py
Needs: numpy, pandas, scipy, scikit-learn, matplotlib, and cbct_statistics.py in the same folder.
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
from sklearn.metrics import roc_curve

from cbct_statistics import MODELS

# ============================== SETTINGS ====================================
RESULTS_DIR = "results"
FIG_DIR = "figures"
DPI = 300
N_BOOT = 2000
SEED = 42
SHOW_OPERATING_POINTS = True
INCLUDE_VLM_POINTS = False
SHOW_INSET = True
PANELS = [("A", None, "All test images"), ("B", "both", "Images showing both sinuses")]
# ============================================================================

BACKBONE_COLORS = {"vgg16": "#0072B2", "resnet50": "#D55E00", "densenet121": "#009E73",
                   "efficientnetb0": "#CC79A7", "whitearearatio": "#555555"}
BACKBONE_NAMES = {"vgg16": "VGG16", "resnet50": "ResNet50", "densenet121": "DenseNet121",
                  "efficientnetb0": "EfficientNetB0"}
VLM_NAMES = {"medgemma-4b-it": "MedGemma-4B", "qwen3-vl-8b-instruct": "Qwen3-VL-8B"}
VLM_MARKERS = ["D", "s", "^", "v"]

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42})


def fast_auc(y, s):
    y = np.asarray(y)
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot_auc(y, s):
    n = len(y)
    idx = np.random.RandomState(SEED).randint(0, n, size=(N_BOOT, n))
    b = np.array([fast_auc(y[i], s[i]) for i in idx])
    return fast_auc(y, s), np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5)


def style(tag):
    """Colour, line style and label for a model tag."""
    if tag.startswith("whitearearatio"):
        return BACKBONE_COLORS["whitearearatio"], ":", "Ratio only"
    stem, kind = tag.rsplit("_", 1)
    ls = "--" if kind == "feature" else "-"
    return BACKBONE_COLORS[stem], ls, BACKBONE_NAMES[stem] + (" + ratio" if kind == "feature" else "")


def load_cnn(tag, vis):
    d = pd.read_csv(os.path.join(RESULTS_DIR, f"{tag}_test_predictions.csv"))
    if vis:
        d = d[d["vis"] == vis]
    return d["label"].values.astype(int), d["prob"].values.astype(float)


def vlm_points(vis):
    pts = []
    for f in sorted(glob.glob(os.path.join(RESULTS_DIR, "*_zeroshot_predictions.csv"))):
        stem = os.path.basename(f).replace("_zeroshot_predictions.csv", "")
        d = pd.read_csv(f)
        if vis:
            d = d[d["vis"] == vis]
        d = d[d["pred"].notna()]
        y, p = d["label"].values.astype(int), d["pred"].values.astype(int)
        if (y == 1).sum() == 0 or (y == 0).sum() == 0:
            continue
        tpr = ((p == 1) & (y == 1)).sum() / (y == 1).sum()
        fpr = ((p == 1) & (y == 0)).sum() / (y == 0).sum()
        pts.append((VLM_NAMES.get(stem, stem), fpr, tpr, len(y)))
    return pts


def main():
    tags = [t for t in MODELS if os.path.exists(os.path.join(RESULTS_DIR, f"{t}_test_predictions.csv"))]
    if not tags:
        raise SystemExit("No prediction files found in ./" + RESULTS_DIR)
    print("Making ROC curves...")

    order = sorted(tags, key=lambda t: -fast_auc(*load_cnn(t, None)))       # same order in both panels
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 9.2))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.95, bottom=0.30, wspace=0.14)
    rows, vlm_notes = [], []
    for ax, (letter, vis, desc) in zip(axes, PANELS):
        n_img = None
        entries = []
        for tag in order:
            y, prob = load_cnn(tag, vis)
            n_img = len(y)
            auc, lo, hi = boot_auc(y, prob)
            entries.append((tag, y, prob, auc))
            rows.append({"Panel": letter, "Subset": desc, "Row": MODELS[tag][0], "Model": style(tag)[2],
                         "Images": len(y), "AUC-ROC": auc, "AUC CI low": lo, "AUC CI high": hi})

        inset = None
        if SHOW_INSET:
            inset = ax.inset_axes([0.46, 0.09, 0.50, 0.42])
        for tag, y, prob, auc in entries:
            color, ls, label = style(tag)
            fpr, tpr, _ = roc_curve(y, prob)
            for a in ([ax, inset] if inset is not None else [ax]):
                a.plot(fpr, tpr, color=color, ls=ls, lw=1.6 if a is ax else 1.4)
            if SHOW_OPERATING_POINTS:
                thr = MODELS[tag][2]
                pred = (prob >= thr).astype(int)
                sens = ((pred == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)
                fp_rate = ((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)
                for a in ([ax, inset] if inset is not None else [ax]):
                    a.plot(fp_rate, sens, "o", color=color, ms=4.5, mec="white", mew=0.6, zorder=5)
        ax.plot([0, 1], [0, 1], color="#999999", lw=0.9, ls="-", zorder=0)

        handles = [Line2D([0], [0], color=style(t)[0], ls=style(t)[1], lw=1.8,
                          label=f"{style(t)[2]} (AUC {a:.3f})") for t, _, _, a in entries]
        if INCLUDE_VLM_POINTS:
            for k, (name, fpr, tpr, n) in enumerate(vlm_points(vis)):
                m = VLM_MARKERS[k % len(VLM_MARKERS)]
                ax.plot(fpr, tpr, m, color="black", mfc="white", ms=8, mew=1.4, zorder=6)
                handles.append(Line2D([0], [0], marker=m, color="black", mfc="white", mew=1.4, lw=0, ms=7,
                                      label=f"{name}, zero-shot (n = {n})"))
                vlm_notes.append(n)
        ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01)
        ax.set_aspect("equal")
        ax.set_xlabel("False positive rate (1 - specificity)")
        ax.set_ylabel("True positive rate (sensitivity)")
        ax.set_title(f"{letter}  {desc} (n = {n_img})", loc="left", fontweight="bold")
        ax.grid(True, lw=0.4, alpha=0.5)
        ax.set_axisbelow(True)
        if inset is not None:
            inset.set_xlim(0, 0.30); inset.set_ylim(0.70, 1.0)
            inset.grid(True, lw=0.3, alpha=0.5)
            inset.tick_params(labelsize=7)
            inset.set_title("zoom", fontsize=7, pad=2)
            ind = ax.indicate_inset_zoom(inset, edgecolor="#666666")
            connectors = getattr(ind, "connectors", None)          # matplotlib >= 3.10
            if connectors is None:                                 # older matplotlib: (rectangle, connectors)
                connectors = ind[1]
            for c in connectors:
                if c is not None:
                    c.set_visible(False)
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2,
                  frameon=False, fontsize=8)

    note = ("Dots on the curves: validation-tuned operating point of each model. "
            "Diamonds and squares: zero-shot VLMs, which return labels and therefore have no ROC curve; "
            "they were tested on their own random sample of images.")
    fig.text(0.5, 0.075, note, ha="center", fontsize=8, color="#555555", wrap=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_roc.{ext}"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {FIG_DIR}/fig_roc.png and .pdf")
    out = os.path.join(RESULTS_DIR, "values_roc.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"  AUC values with 95% CI saved to {out}")


if __name__ == "__main__":
    main()
