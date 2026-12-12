"""
Confusion matrices for every model, drawn from the saved prediction files (nothing is retrained).

Reads (from ./results):
    <model>_test_predictions.csv        CNN models M1-M9 (uses the validation-tuned thresholds
                                        listed in cbct_statistics.py)
    *_zeroshot_predictions.csv          zero-shot VLMs (optional)

Saves PNG (300 dpi) and PDF files in ./figures:
    fig_confusion_all.*      CNN models, all test images        (2 rows: image only / with ratio)
    fig_confusion_both.*     CNN models, images showing both sinuses only
    fig_confusion_vlm.*      zero-shot VLMs (their own image sample)
and a table of the counts:   results/confusion_counts.csv

Each cell shows the count and, in brackets, the percentage of that true class (row).
The colour shows the same row percentage, so classes of different size can be compared.

Run from the folder that contains the results folder:   python cbct_confusion_matrices.py
Needs: numpy, pandas, matplotlib, and cbct_statistics.py in the same folder.
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cbct_statistics import MODELS

# ============================== SETTINGS ====================================
RESULTS_DIR = "results"
FIG_DIR = "figures"
DPI = 300
SETS = [("all", None, "all test images"),
        ("both", "both", "images showing both sinuses")]    # (name, visibility filter, description)
INCLUDE_VLM = True
CMAP = "Blues"
# ============================================================================

LABELS = {
    "M1": "Ratio only", "M2": "VGG16", "M3": "VGG16 + ratio",
    "M4": "ResNet50", "M5": "ResNet50 + ratio", "M6": "DenseNet121",
    "M7": "DenseNet121 + ratio", "M8": "EfficientNetB0", "M9": "EfficientNetB0 + ratio",
}
# figure layout: (row, column) -> model row id
LAYOUT = {(1, 0): "M1", (0, 1): "M2", (0, 2): "M4", (0, 3): "M6", (0, 4): "M8",
          (1, 1): "M3", (1, 2): "M5", (1, 3): "M7", (1, 4): "M9"}
CLASS_NAMES = ["No thickening", "Thickening"]

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {FIG_DIR}/{name}.png and .pdf")


def confusion(y, pred):
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tp = int(((pred == 1) & (y == 1)).sum())
    return np.array([[tn, fp], [fn, tp]])


def draw(ax, cm, title):
    row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(row_pct, cmap=CMAP, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            color = "white" if row_pct[i, j] > 0.55 else "black"
            ax.text(j, i - 0.08, f"{cm[i, j]}", ha="center", va="center", fontsize=12,
                    fontweight="bold", color=color)
            ax.text(j, i + 0.22, f"({row_pct[i, j] * 100:.1f}%)", ha="center", va="center",
                    fontsize=8, color=color)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No\nthickening", "Thickening"], fontsize=7)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["No\nthickening", "Thickening"], fontsize=7, rotation=90, va="center")
    ax.set_xlabel("Predicted", fontsize=8)
    ax.set_ylabel("True", fontsize=8)
    ax.set_title(title, fontsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def cnn_figure(name, vis, desc, counts_rows):
    fig, axes = plt.subplots(2, 5, figsize=(13.2, 6.4))
    for ax in axes.ravel():
        ax.axis("off")
    for (r, c), row_id in LAYOUT.items():
        tag = next(t for t, v in MODELS.items() if v[0] == row_id)
        f = os.path.join(RESULTS_DIR, f"{tag}_test_predictions.csv")
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f)
        if vis:
            d = d[d["vis"] == vis]
        y = d["label"].values.astype(int)
        thr = MODELS[tag][2]
        pred = (d["prob"].values >= thr).astype(int)
        cm = confusion(y, pred)
        ax = axes[r, c]
        ax.axis("on")
        draw(ax, cm, f"{row_id}: {LABELS[row_id]}\nthreshold {thr:.3f}")
        counts_rows.append({"Set": name, "Row": row_id, "Model": LABELS[row_id], "Images": len(y),
                            "TN": cm[0, 0], "FP": cm[0, 1], "FN": cm[1, 0], "TP": cm[1, 1]})
    fig.text(0.015, 0.73, "Image only", rotation=90, va="center", fontsize=10, fontweight="bold")
    fig.text(0.015, 0.29, "Uses white area ratio", rotation=90, va="center", fontsize=10, fontweight="bold")
    fig.suptitle(f"Confusion matrices at the validation-tuned threshold ({desc})", fontsize=11, y=0.995)
    fig.tight_layout(rect=(0.03, 0, 1, 0.96), h_pad=2.0)
    save(fig, f"fig_confusion_{name}")


def vlm_figure(counts_rows):
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, "*_zeroshot_predictions.csv")))
    if not files:
        print("  (no VLM prediction files found; VLM figure skipped)")
        return
    fig, axes = plt.subplots(1, len(files), figsize=(3.3 * len(files) + 0.6, 3.6), squeeze=False)
    for ax, f in zip(axes[0], files):
        model = os.path.basename(f).replace("_zeroshot_predictions.csv", "")
        d = pd.read_csv(f)
        d = d[d["pred"].notna()]
        y, pred = d["label"].values.astype(int), d["pred"].values.astype(int)
        cm = confusion(y, pred)
        draw(ax, cm, f"{model}\nzero-shot, n = {len(y)}")
        counts_rows.append({"Set": "vlm", "Row": "VLM", "Model": model, "Images": len(y),
                            "TN": cm[0, 0], "FP": cm[0, 1], "FN": cm[1, 0], "TP": cm[1, 1]})
    fig.suptitle("Zero-shot VLMs: confusion matrices", fontsize=11, y=1.02)
    fig.tight_layout()
    save(fig, "fig_confusion_vlm")


def main():
    print("Making confusion matrices...")
    counts_rows = []
    for name, vis, desc in SETS:
        cnn_figure(name, vis, desc, counts_rows)
    if INCLUDE_VLM:
        vlm_figure(counts_rows)
    if not counts_rows:
        raise SystemExit("No prediction files found in ./" + RESULTS_DIR)
    out = os.path.join(RESULTS_DIR, "confusion_counts.csv")
    pd.DataFrame(counts_rows).to_csv(out, index=False)
    print(f"Counts saved to {out}")


if __name__ == "__main__":
    main()
