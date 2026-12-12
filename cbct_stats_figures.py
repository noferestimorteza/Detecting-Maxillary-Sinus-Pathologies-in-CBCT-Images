"""
Figures for the statistical summary (Results section).

Reads the CSV files written by cbct_statistics.py and cbct_subgroup_metrics.py:
    results/stats_summary_numeric.csv          metrics with 95% CIs, all test images
    results/stats_pairwise.csv                 paired comparisons (AUC difference, Holm p-values)
    results/subgroup_both_metrics_numeric.csv  metrics with 95% CIs, both-sinus images (optional)

and saves PNG (300 dpi) and PDF files in ./figures:
    fig_metrics_<set>.*        dot plot: accuracy, sensitivity, specificity, F1, AUC for every model
    fig_ratio_effect_<set>.*   AUC without vs with the white area ratio, per backbone
    fig_auc_differences_all.*  forest plot of the paired AUC differences (all test images only)

<set> is "all" (all test images) or "both" (images showing both sinuses).
Run from the folder that contains the results folder:   python cbct_stats_figures.py
Needs: numpy, pandas, matplotlib.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# ============================== SETTINGS ====================================
RESULTS_DIR = "results"
FIG_DIR = "figures"
DPI = 300
ALPHA = 0.05               # Holm-adjusted p-value below this = "significant" (filled marker)
DATASETS = [               # (short name, summary file, description)
    ("all",  "stats_summary_numeric.csv",         "all test images"),
    ("both", "subgroup_both_metrics_numeric.csv", "images showing both sinuses"),
]
PAIRS_FILE = "stats_pairwise.csv"
# ============================================================================

LABELS = {
    "M1": "Ratio only", "M2": "VGG16", "M3": "VGG16 + ratio",
    "M4": "ResNet50", "M5": "ResNet50 + ratio", "M6": "DenseNet121",
    "M7": "DenseNet121 + ratio", "M8": "EfficientNetB0", "M9": "EfficientNetB0 + ratio",
}
GROUP = {"M1": "ratio", **{f"M{i}": "image" for i in (2, 4, 6, 8)},
         **{f"M{i}": "fusion" for i in (3, 5, 7, 9)}}
COLORS = {"image": "#0072B2", "fusion": "#D55E00", "ratio": "#7F7F7F"}   # colour-blind safe
GROUP_NAMES = {"image": "Image only", "fusion": "Image + white area ratio", "ratio": "White area ratio only"}
BACKBONES = [("VGG16", "M2", "M3"), ("ResNet50", "M4", "M5"),
             ("DenseNet121", "M6", "M7"), ("EfficientNetB0", "M8", "M9")]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 100,
})


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {FIG_DIR}/{name}.png and .pdf")


def load_summary(path):
    d = pd.read_csv(path)
    d = d[d["Row"].astype(str).str.match(r"^M\d+$")].copy()      # CNN rows only (skip VLM rows)
    return d.set_index("Row", drop=False)


def err(r, col):
    v = r[col]
    return [[max(v - r[col + " CI low"], 0)], [max(r[col + " CI high"] - v, 0)]]


def fig_metrics(df, tag, desc):
    panels = [("Accuracy", "Accuracy"), ("Recall (Sensitivity)", "Sensitivity"),
              ("Specificity", "Specificity"), ("F1-score", "F1-score"), ("AUC-ROC", "AUC-ROC")]
    d = df.sort_values("AUC-ROC", ascending=True)                 # best model at the top
    y = np.arange(len(d))
    lows = [d[c + " CI low"].min() for c, _ in panels]
    xmin = max(0.0, np.floor((min(lows) - 0.02) * 20) / 20)

    fig, axes = plt.subplots(1, 5, figsize=(13, 0.42 * len(d) + 1.9), sharey=True)
    for ax, (col, title) in zip(axes, panels):
        for yi, (_, r) in zip(y, d.iterrows()):
            ax.errorbar(r[col], yi, xerr=err(r, col), fmt="o", ms=5, capsize=2.5, lw=1.2,
                        color=COLORS[GROUP[r["Row"]]])
        ax.set_title(title)
        ax.set_xlim(xmin, 1.0)
        ax.xaxis.grid(True, lw=0.4, alpha=0.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABELS[r] for r in d["Row"]])
    handles = [Line2D([0], [0], marker="o", color=COLORS[g], lw=1.2, label=GROUP_NAMES[g])
               for g in ("image", "fusion", "ratio") if g in {GROUP[r] for r in d["Row"]}]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"Test performance with 95% bootstrap CI ({desc})", y=1.0, fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    save(fig, f"fig_metrics_{tag}")


def fig_ratio_effect(df, tag, desc):
    rows = [(n, a, b) for n, a, b in BACKBONES if a in df.index and b in df.index]
    if not rows:
        return
    off = 0.16                                   # vertical offset so the two intervals do not overlap
    fig, ax = plt.subplots(figsize=(6.4, 0.95 * len(rows) + 1.6))
    for i, (name, a, b) in enumerate(rows):
        yi = len(rows) - 1 - i
        ra, rb = df.loc[a], df.loc[b]
        ax.plot([ra["AUC-ROC"], rb["AUC-ROC"]], [yi + off, yi - off], color="#BBBBBB", lw=1.5, zorder=1)
        ax.errorbar(ra["AUC-ROC"], yi + off, xerr=err(ra, "AUC-ROC"), fmt="o", ms=6, capsize=3,
                    color=COLORS["image"], zorder=3)
        ax.errorbar(rb["AUC-ROC"], yi - off, xerr=err(rb, "AUC-ROC"), fmt="o", ms=6, capsize=3,
                    color=COLORS["fusion"], zorder=3)
        ax.text(1.01, yi, f"{rb['AUC-ROC'] - ra['AUC-ROC']:+.3f}", va="center", ha="left", fontsize=9,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([n for n, _, _ in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("AUC-ROC (95% bootstrap CI)")
    ax.set_title(f"Effect of adding the white area ratio ({desc})")
    ax.text(1.01, 1.0, "Change", transform=ax.transAxes, ha="left", fontsize=9)
    ax.xaxis.grid(True, lw=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    handles = [Line2D([0], [0], marker="o", color=COLORS["image"], lw=0, label="Without ratio"),
               Line2D([0], [0], marker="o", color=COLORS["fusion"], lw=0, label="With ratio")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, f"fig_ratio_effect_{tag}")


def pair_label(comp):
    comp = comp.replace("Effect of White Area Ratio: ", "")
    return comp.replace("vs ratio-only baseline", "vs ratio only")


def fig_auc_differences(pairs):
    pairs = pairs.copy()
    is_ratio = pairs["Comparison"].str.startswith("Effect of")
    is_base = pairs["Comparison"].str.contains("ratio-only")
    sections = [
        ("Adding the white area ratio (with minus without)", pairs[is_ratio]),
        ("Image-only backbones (first minus second)", pairs[~is_ratio & ~is_base]),
        ("CNN versus ratio-only baseline", pairs[is_base]),
    ]
    sections = [(t, s) for t, s in sections if len(s)]
    top = [s for s in sections[:2]]
    bottom = sections[2:] if len(sections) == 3 else []
    if len(sections) < 3:
        top, bottom = sections, []

    n_top = sum(len(s) for _, s in top) + len(top)
    n_bot = sum(len(s) for _, s in bottom) + len(bottom)
    ratios = [max(n_top, 1)] + ([n_bot] if n_bot else [])
    fig, axes = plt.subplots(len(ratios), 1, figsize=(7.4, 0.36 * (n_top + n_bot) + 2.2),
                             gridspec_kw={"height_ratios": ratios}, squeeze=False)
    axes = axes[:, 0]

    def draw(ax, secs, xlabel):
        y, ticks, labels = 0, [], []
        for title, s in secs:
            ax.text(0.0, y, title, transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=9, fontweight="bold", clip_on=False)
            ticks.append(y); labels.append("")
            y -= 1
            for _, r in s.iterrows():
                sig = r["AUC p (Holm)"] < ALPHA
                col = COLORS["image"]
                ax.plot([r["AUC diff CI low"], r["AUC diff CI high"]], [y, y], color=col, lw=1.6, zorder=2)
                ax.plot(r["AUC diff (A-B)"], y, "o", ms=6.5, color=col,
                        mfc=col if sig else "white", mew=1.4, zorder=3)
                p = r["AUC p (Holm)"]
                ax.text(1.01, y, "p<0.001" if p < 0.001 else f"p={p:.3f}", transform=ax.get_yaxis_transform(),
                        va="center", ha="left", fontsize=8, color="black" if sig else "#777777")
                ticks.append(y); labels.append(pair_label(r["Comparison"]))
                y -= 1
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)
        ax.set_ylim(y + 0.3, 0.7)
        ax.set_xlabel(xlabel)
        ax.xaxis.grid(True, lw=0.4, alpha=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)

    draw(axes[0], top, "Difference in AUC-ROC (95% bootstrap CI)")
    if bottom:
        draw(axes[1], bottom, "Difference in AUC-ROC (95% bootstrap CI)")
    handles = [Line2D([0], [0], marker="o", color=COLORS["image"], mfc=COLORS["image"], lw=0,
                      label=f"Holm-adjusted p < {ALPHA}"),
               Line2D([0], [0], marker="o", color=COLORS["image"], mfc="white", mew=1.4, lw=0,
                      label="Not significant")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=1.6)
    save(fig, "fig_auc_differences_all")


def main():
    print("Making figures...")
    made = 0
    for tag, fname, desc in DATASETS:
        path = os.path.join(RESULTS_DIR, fname)
        if not os.path.exists(path):
            print(f"  (skipped {tag}: {path} not found)")
            continue
        df = load_summary(path)
        fig_metrics(df, tag, desc)
        fig_ratio_effect(df, tag, desc)
        made += 1
    pp = os.path.join(RESULTS_DIR, PAIRS_FILE)
    if os.path.exists(pp):
        fig_auc_differences(pd.read_csv(pp))
        made += 1
    else:
        print(f"  (skipped paired-difference figure: {pp} not found)")
    if not made:
        raise SystemExit("No input files found. Run cbct_statistics.py (and cbct_subgroup_metrics.py) first.")
    print(f"Done. Figures are in ./{FIG_DIR}")


if __name__ == "__main__":
    main()
