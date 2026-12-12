"""
Statistics for the nine models (M1-M9), computed from the saved test predictions.

Reads  results/<tag>_test_predictions.csv  (written by the training scripts) and produces:
  1. every metric with a 95% bootstrap confidence interval
  2. paired comparisons between models: difference in AUC (paired bootstrap) and difference
     in accuracy (exact McNemar test), with Holm correction for the many comparisons
  3. CSV files in results/ that you can paste into the paper

Run from the same folder as the other scripts:   python cbct_statistics.py
Needs only numpy, pandas, scikit-learn, scipy.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

# ============================== SETTINGS ====================================
RESULTS_DIR = "results"
N_BOOT = 2000              # bootstrap resamples of the test images
SEED = 42
ACC_TOLERANCE = 0.005      # warn if recomputed accuracy differs from the reported one by more

# tag -> (row, display name, validation-tuned threshold, accuracy you reported at that threshold)
# The thresholds are the "val-tuned threshold" values printed in your reports.
MODELS = {
    "whitearearatio_logreg":  ("M1", "White Area Ratio Logistic Regression",        0.544, 0.7140),
    "vgg16_only":             ("M2", "VGG16 Transfer Learning",                     0.182, 0.9025),
    "vgg16_feature":          ("M3", "VGG16 Transfer Learning + White Area Ratio",  0.099, 0.8898),
    "resnet50_only":          ("M4", "ResNet50 Transfer Learning",                  0.178, 0.9068),
    "resnet50_feature":       ("M5", "ResNet50 Transfer Learning + White Area Ratio", 0.499, 0.8856),
    "densenet121_only":       ("M6", "DenseNet121 Transfer Learning",               0.354, 0.8644),
    "densenet121_feature":    ("M7", "DenseNet121 Transfer Learning + White Area Ratio", 0.339, 0.8559),
    "efficientnetb0_only":    ("M8", "EfficientNetB0 Transfer Learning",            0.732, 0.8708),
    "efficientnetb0_feature": ("M9", "EfficientNetB0 Transfer Learning + White Area Ratio", 0.409, 0.8369),
}

# comparisons: (label, tag A, tag B). The difference is always A minus B.
PAIRS = [
    ("Effect of White Area Ratio: VGG16",          "vgg16_feature",          "vgg16_only"),
    ("Effect of White Area Ratio: ResNet50",       "resnet50_feature",       "resnet50_only"),
    ("Effect of White Area Ratio: DenseNet121",    "densenet121_feature",    "densenet121_only"),
    ("Effect of White Area Ratio: EfficientNetB0", "efficientnetb0_feature", "efficientnetb0_only"),
    ("VGG16 vs ResNet50",                          "vgg16_only",             "resnet50_only"),
    ("VGG16 vs DenseNet121",                       "vgg16_only",             "densenet121_only"),
    ("VGG16 vs EfficientNetB0",                    "vgg16_only",             "efficientnetb0_only"),
    ("ResNet50 vs DenseNet121",                    "resnet50_only",          "densenet121_only"),
    ("ResNet50 vs EfficientNetB0",                 "resnet50_only",          "efficientnetb0_only"),
    ("DenseNet121 vs EfficientNetB0",              "densenet121_only",       "efficientnetb0_only"),
    ("VGG16 vs ratio-only baseline",               "vgg16_only",             "whitearearatio_logreg"),
    ("ResNet50 vs ratio-only baseline",            "resnet50_only",          "whitearearatio_logreg"),
    ("DenseNet121 vs ratio-only baseline",         "densenet121_only",       "whitearearatio_logreg"),
    ("EfficientNetB0 vs ratio-only baseline",      "efficientnetb0_only",    "whitearearatio_logreg"),
]
# ============================================================================

METRICS = ["Accuracy", "Precision", "Recall (Sensitivity)", "Specificity", "F1-score", "AUC-ROC"]


def load_predictions():
    """Load every model's test predictions and align them on the image path."""
    data, ref = {}, None
    for tag in MODELS:
        f = os.path.join(RESULTS_DIR, f"{tag}_test_predictions.csv")
        if not os.path.exists(f):
            print(f"!! missing {f} (model skipped)")
            continue
        d = pd.read_csv(f).drop_duplicates("path").set_index("path")
        if ref is None:
            ref = d
        data[tag] = d
    if ref is None:
        raise SystemExit("No prediction files found. Run the training scripts first.")
    paths = ref.index
    for tag, d in data.items():
        if set(d.index) != set(paths):
            raise SystemExit(f"{tag}: test images differ from the other models (different split?)")
        d = d.reindex(paths)
        if not (d["label"].values == ref["label"].values).all():
            raise SystemExit(f"{tag}: labels do not match the other models")
        data[tag] = d
    y = ref["label"].values.astype(int)
    probs = {t: d["prob"].values.astype(float) for t, d in data.items()}
    return y, probs, paths


def counts(y, pred):
    tp = ((pred == 1) & (y == 1)).sum(-1)
    tn = ((pred == 0) & (y == 0)).sum(-1)
    fp = ((pred == 1) & (y == 0)).sum(-1)
    fn = ((pred == 0) & (y == 1)).sum(-1)
    return tp, tn, fp, fn


def metrics_from_counts(tp, tn, fp, fn):
    tp, tn, fp, fn = [np.asarray(v, dtype=float) for v in (tp, tn, fp, fn)]
    acc = (tp + tn) / (tp + tn + fp + fn)
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    spec = np.divide(tn, tn + fp, out=np.zeros_like(tn), where=(tn + fp) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)
    return acc, prec, rec, spec, f1


def holm(pvals):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def main():
    y, probs, paths = load_predictions()
    n = len(y)
    print(f"Test images: {n}  (thickening: {int(y.sum())}, no thickening: {int((y == 0).sum())})")
    tags = [t for t in MODELS if t in probs]

    preds = {t: (probs[t] >= MODELS[t][2]).astype(int) for t in tags}

    # sanity check: recomputed accuracy vs the accuracy you reported
    print("\nCheck against your reported accuracies:")
    for t in tags:
        acc = (preds[t] == y).mean()
        rep = MODELS[t][3]
        flag = "OK" if abs(acc - rep) <= ACC_TOLERANCE else "<< DIFFERENT: check threshold / CSV run"
        print(f"  {MODELS[t][0]} {t:<24} recomputed={acc:.4f}  reported={rep:.4f}  {flag}")

    # ---------- bootstrap (same resampled images for every model -> paired) ----------
    rng = np.random.RandomState(SEED)
    idx = rng.randint(0, n, size=(N_BOOT, n))
    yb = y[idx]
    valid = (yb.sum(1) > 0) & (yb.sum(1) < n)          # resamples that contain both classes
    point, boot = {}, {}
    for t in tags:
        pe = counts(y, preds[t])
        acc0, prec0, rec0, spec0, f10 = metrics_from_counts(*pe)
        auc0 = roc_auc_score(y, probs[t])
        point[t] = np.array([acc0, prec0, rec0, spec0, f10, auc0])

        pb = preds[t][idx]
        acc, prec, rec, spec, f1 = metrics_from_counts(*counts(yb, pb))
        auc = np.full(N_BOOT, np.nan)
        for b in np.where(valid)[0]:
            auc[b] = roc_auc_score(yb[b], probs[t][idx[b]])
        boot[t] = np.vstack([acc, prec, rec, spec, f1, auc]).T[valid]
    print(f"\nBootstrap: {int(valid.sum())} valid resamples of {N_BOOT}")

    rows, rows_fmt = [], []
    for t in tags:
        lo = np.percentile(boot[t], 2.5, axis=0)
        hi = np.percentile(boot[t], 97.5, axis=0)
        row = {"Row": MODELS[t][0], "Model": MODELS[t][1], "Threshold": MODELS[t][2]}
        rowf = dict(row)
        for j, m in enumerate(METRICS):
            row[m], row[m + " CI low"], row[m + " CI high"] = point[t][j], lo[j], hi[j]
            rowf[m] = f"{point[t][j]:.4f} ({lo[j]:.4f}-{hi[j]:.4f})"
        rows.append(row)
        rows_fmt.append(rowf)
    summary = pd.DataFrame(rows)
    summary_fmt = pd.DataFrame(rows_fmt)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_colwidth", 60)
    print("\n=== Metrics with 95% bootstrap CI (validation-tuned threshold) ===")
    print(summary_fmt.drop(columns=["Model"]).to_string(index=False))

    # ---------- paired comparisons ----------
    prow = []
    for label, a, b in PAIRS:
        if a not in tags or b not in tags:
            continue
        ja = boot[a][:, 5] - boot[b][:, 5]                 # AUC difference per resample
        d_auc = point[a][5] - point[b][5]
        lo, hi = np.percentile(ja, [2.5, 97.5])
        p_boot = min(1.0, 2 * min((ja <= 0).mean(), (ja >= 0).mean()))
        p_boot = max(p_boot, 1.0 / len(ja))

        ca = preds[a] == y
        cb = preds[b] == y
        n_ab = int((ca & ~cb).sum())                       # A right, B wrong
        n_ba = int((~ca & cb).sum())                       # A wrong, B right
        p_mc = 1.0 if n_ab + n_ba == 0 else binomtest(n_ab, n_ab + n_ba, 0.5).pvalue
        prow.append({
            "Comparison": label, "A": MODELS[a][0], "B": MODELS[b][0],
            "AUC A": point[a][5], "AUC B": point[b][5],
            "AUC diff (A-B)": d_auc, "AUC diff CI low": lo, "AUC diff CI high": hi,
            "AUC p (bootstrap)": p_boot,
            "Acc diff (A-B)": point[a][0] - point[b][0],
            "A right, B wrong": n_ab, "A wrong, B right": n_ba,
            "Accuracy p (McNemar)": p_mc,
        })
    pairs = pd.DataFrame(prow)
    pairs["AUC p (Holm)"] = holm(pairs["AUC p (bootstrap)"].values)
    pairs["Accuracy p (Holm)"] = holm(pairs["Accuracy p (McNemar)"].values)

    show = pd.DataFrame({
        "Comparison": pairs["Comparison"],
        "AUC diff (95% CI)": [f"{d:+.4f} ({l:+.4f} to {h:+.4f})" for d, l, h in zip(
            pairs["AUC diff (A-B)"], pairs["AUC diff CI low"], pairs["AUC diff CI high"])],
        "p AUC": pairs["AUC p (bootstrap)"].map(fmt_p),
        "p AUC Holm": pairs["AUC p (Holm)"].map(fmt_p),
        "Acc diff": pairs["Acc diff (A-B)"].map(lambda v: f"{v:+.4f}"),
        "p Acc (McNemar)": pairs["Accuracy p (McNemar)"].map(fmt_p),
        "p Acc Holm": pairs["Accuracy p (Holm)"].map(fmt_p),
    })
    print("\n=== Paired comparisons (difference = first model minus second model) ===")
    print(show.to_string(index=False))
    print("\nA positive AUC difference means the first model scored higher. "
          "Use the Holm-adjusted p-values when you state that a difference is significant "
          "(adjusted p < 0.05); several comparisons were made on the same 472 images.")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary.to_csv(os.path.join(RESULTS_DIR, "stats_summary_numeric.csv"), index=False)
    summary_fmt.to_csv(os.path.join(RESULTS_DIR, "stats_summary_for_paper.csv"), index=False)
    pairs.to_csv(os.path.join(RESULTS_DIR, "stats_pairwise.csv"), index=False)
    print(f"\nSaved in ./{RESULTS_DIR}: stats_summary_for_paper.csv, stats_summary_numeric.csv, "
          f"stats_pairwise.csv")


if __name__ == "__main__":
    main()
