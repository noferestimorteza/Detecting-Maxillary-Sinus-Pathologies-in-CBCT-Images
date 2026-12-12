"""
Metrics for ONE visibility subgroup of the test images (default: images showing BOTH sinuses).

For every CNN model (M1-M9) and every zero-shot VLM it recomputes, only on the chosen subgroup:
Accuracy, Precision, Recall (Sensitivity), Specificity, F1-score and AUC-ROC, each with a
95% bootstrap confidence interval.

It reads the saved prediction files in ./results, so no model has to be run again:
    results/<model>_test_predictions.csv          (CNNs, written by the training scripts)
    results/*_zeroshot_predictions.csv            (VLMs, optional)
Thresholds are the validation-tuned ones from cbct_statistics.py (they are NOT re-tuned on the
subgroup, so no information from the test images is used).

Run from the folder that contains cbct_statistics.py:   python cbct_subgroup_metrics.py
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from cbct_statistics import MODELS, counts, metrics_from_counts

# ============================== SETTINGS ====================================
SUBGROUP = "both"          # "both", "left" or "right"  (None = all test images)
RESULTS_DIR = "results"
N_BOOT = 2000
SEED = 42
# ============================================================================

COLS = ["Accuracy", "Precision", "Recall (Sensitivity)", "Specificity", "F1-score", "AUC-ROC"]


def fast_auc(y, s):
    y = np.asarray(y)
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def evaluate(y, pred, score):
    """Point estimates and 95% bootstrap CI for the six metrics. score may be None (no AUC)."""
    n = len(y)
    acc, prec, rec, spec, f1 = metrics_from_counts(*counts(y[None, :], pred[None, :]))
    point = [acc[0], prec[0], rec[0], spec[0], f1[0],
             fast_auc(y, score) if score is not None else np.nan]
    idx = np.random.RandomState(SEED).randint(0, n, size=(N_BOOT, n))
    a, p, r, s, f = metrics_from_counts(*counts(y[idx], pred[idx]))
    boot = [a, p, r, s, f]
    if score is not None:
        boot.append(np.array([fast_auc(y[i], score[i]) for i in idx]))
    else:
        boot.append(np.full(N_BOOT, np.nan))
    lo = [np.nanpercentile(b, 2.5) if not np.isnan(b).all() else np.nan for b in boot]
    hi = [np.nanpercentile(b, 97.5) if not np.isnan(b).all() else np.nan for b in boot]
    return point, lo, hi


def add_row(rows_num, rows_txt, row_id, name, y, pred, score):
    point, lo, hi = evaluate(y, pred, score)
    num = {"Row": row_id, "Model": name, "Images": len(y),
           "With thickening": int(y.sum()), "Without thickening": int((y == 0).sum())}
    txt = dict(num)
    for j, c in enumerate(COLS):
        num[c], num[c + " CI low"], num[c + " CI high"] = point[j], lo[j], hi[j]
        txt[c] = "n/a" if np.isnan(point[j]) else f"{point[j]:.4f} ({lo[j]:.4f}-{hi[j]:.4f})"
    rows_num.append(num)
    rows_txt.append(txt)


def main():
    label = SUBGROUP if SUBGROUP else "all"
    rows_num, rows_txt = [], []

    for tag, (row, name, thr, _acc) in MODELS.items():
        f = os.path.join(RESULTS_DIR, f"{tag}_test_predictions.csv")
        if not os.path.exists(f):
            print(f"!! missing {f} (skipped)")
            continue
        d = pd.read_csv(f)
        if SUBGROUP:
            d = d[d["vis"] == SUBGROUP]
        y = d["label"].values.astype(int)
        prob = d["prob"].values.astype(float)
        add_row(rows_num, rows_txt, row, name, y, (prob >= thr).astype(int), prob)

    for f in sorted(glob.glob(os.path.join(RESULTS_DIR, "*_zeroshot_predictions.csv"))):
        model = os.path.basename(f).replace("_zeroshot_predictions.csv", "")
        d = pd.read_csv(f)
        if SUBGROUP:
            d = d[d["vis"] == SUBGROUP]
        d = d[d["pred"].notna()]
        score = d["score"].values.astype(float) if ("score" in d.columns and d["score"].notna().all()) else None
        add_row(rows_num, rows_txt, "VLM", model + " (zero-shot)", d["label"].values.astype(int),
                d["pred"].values.astype(int), score)

    if not rows_txt:
        raise SystemExit("No prediction files found in ./" + RESULTS_DIR)

    table = pd.DataFrame(rows_txt)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_colwidth", 70)
    print(f"\nSubgroup: {label}\n")
    print(table.drop(columns=["Model"]).to_string(index=False))

    out_txt = os.path.join(RESULTS_DIR, f"subgroup_{label}_metrics_for_paper.csv")
    out_num = os.path.join(RESULTS_DIR, f"subgroup_{label}_metrics_numeric.csv")
    table.to_csv(out_txt, index=False)
    pd.DataFrame(rows_num).to_csv(out_num, index=False)

    # plain values (no intervals), tab-separated, ready to paste into Excel or Word
    print("\nPlain values (tab-separated):")
    print("\t".join(["Model"] + COLS))
    for r in rows_num:
        vals = ["n/a" if np.isnan(r[c]) else f"{r[c]:.4f}" for c in COLS]
        print("\t".join([r["Model"]] + vals))
    print(f"\nSaved: {out_txt}\n       {out_num}")
    print("\nNOTE: subgroup samples are small; read the confidence intervals, not just the point values.")


if __name__ == "__main__":
    main()
