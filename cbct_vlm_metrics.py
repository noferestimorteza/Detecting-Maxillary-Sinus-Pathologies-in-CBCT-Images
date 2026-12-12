"""
Metrics for the zero-shot VLM models (MedGemma, Qwen3-VL, ...).

Reads  results/*_zeroshot_predictions.csv  (written by cbct_local_vlm_zeroshot.py) and prints:
  1. accuracy, precision, recall (sensitivity), specificity, F1, balanced accuracy and MCC
     with 95% bootstrap confidence intervals
  2. the number of unparseable answers, and accuracy when they are counted as wrong
  3. results by sinus visibility (both / left / right)
  4. a paired comparison with each CNN model (exact McNemar test, Holm-corrected)
     on the images that both models answered

Run from the same folder as cbct_statistics.py:   python cbct_vlm_metrics.py
Copy the lab's *_zeroshot_predictions.csv files into ./results first.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest

# reuse the thresholds, helper functions and CNN model list from the statistics script
from cbct_statistics import MODELS as CNN_MODELS, counts, fmt_p, holm, metrics_from_counts

# ============================== SETTINGS ====================================
RESULTS_DIR = "results"
N_BOOT = 2000
SEED = 42
# ============================================================================


def image_key(path):
    """Match images across computers: 'folder/file' in lower case, ignoring the drive and
    the parent directories (the lab machine has different absolute paths)."""
    parts = str(path).replace("\\", "/").split("/")
    return "/".join(parts[-2:]).lower()


def mcc_from_counts(tp, tn, fp, fn):
    tp, tn, fp, fn = [np.asarray(v, dtype=float) for v in (tp, tn, fp, fn)]
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return np.divide(tp * tn - fp * fn, den, out=np.zeros_like(den), where=den > 0)


def all_metrics(y, pred):
    c = counts(y, pred)
    acc, prec, rec, spec, f1 = metrics_from_counts(*c)
    bal = (rec + spec) / 2
    mcc = mcc_from_counts(*c)
    return np.vstack([acc, prec, rec, spec, f1, bal, mcc]).T


NAMES = ["Accuracy", "Precision", "Recall (Sensitivity)", "Specificity",
         "F1-score", "Balanced accuracy", "MCC"]


def load_cnn_predictions():
    out = {}
    for tag, (row, name, thr, _acc) in CNN_MODELS.items():
        f = os.path.join(RESULTS_DIR, f"{tag}_test_predictions.csv")
        if os.path.exists(f):
            d = pd.read_csv(f)
            d["key"] = d["path"].map(image_key)
            d = d.drop_duplicates("key").set_index("key")
            out[tag] = (row, name, (d["prob"].values >= thr).astype(int), d)
    return out


def main():
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, "*_zeroshot_predictions.csv")))
    if not files:
        raise SystemExit(f"No *_zeroshot_predictions.csv files found in ./{RESULTS_DIR}")
    cnn = load_cnn_predictions()
    rng = np.random.RandomState(SEED)
    summary_rows, paper_rows, pair_rows = [], [], []

    for f in files:
        model = os.path.basename(f).replace("_zeroshot_predictions.csv", "")
        d = pd.read_csv(f)
        d["key"] = d["path"].map(image_key)
        n_all = len(d)
        y_all = d["label"].values.astype(int)
        valid = d["pred"].notna().values
        n_invalid = int((~valid).sum())
        base = max(y_all.mean(), 1 - y_all.mean())

        print("\n" + "=" * 78)
        print(f"MODEL: {model}")
        print("=" * 78)
        print(f"Images: {n_all}  (thickening: {int(y_all.sum())}, no thickening: {int((y_all == 0).sum())})")
        print(f"Unparseable answers: {n_invalid} ({n_invalid / n_all:.1%}) - excluded from the metrics below")
        print(f"Majority-class accuracy (always answer the larger class): {base:.4f}")
        if valid.sum() < 100:
            print("WARNING: fewer than 100 valid answers; the confidence intervals will be very wide.")
        if valid.sum() == 0:
            continue

        y = y_all[valid]
        pred = d["pred"].values[valid].astype(int)
        vis = d["vis"].values[valid]
        keys = d["key"].values[valid]
        n = len(y)

        point = all_metrics(y[None, :], pred[None, :])[0]
        idx = rng.randint(0, n, size=(N_BOOT, n))
        boot = all_metrics(y[idx], pred[idx])
        lo, hi = np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)

        tp, tn, fp, fn = [int(v) for v in counts(y, pred)]
        print(f"\nConfusion matrix [[TN FP],[FN TP]]:\n{np.array([[tn, fp], [fn, tp]])}\n")
        row_num = {"Model": model, "Images": n_all, "Valid answers": n, "Unparseable": n_invalid}
        row_txt = dict(row_num)
        for j, m in enumerate(NAMES):
            print(f"  {m:<22} {point[j]:.4f}  (95% CI {lo[j]:.4f} to {hi[j]:.4f})")
            row_num[m], row_num[m + " CI low"], row_num[m + " CI high"] = point[j], lo[j], hi[j]
            row_txt[m] = f"{point[j]:.4f} ({lo[j]:.4f}-{hi[j]:.4f})"
        strict = (pred == y).sum() / n_all
        print(f"  {'Accuracy, invalid=wrong':<22} {strict:.4f}   (unparseable answers counted as errors)")
        print("  AUC: not available (the models return a label, not a probability)")
        row_num["Accuracy (invalid = wrong)"] = row_txt["Accuracy (invalid = wrong)"] = strict
        summary_rows.append(row_num)
        paper_rows.append(row_txt)

        print("\n  By sinus visibility:")
        for v in np.unique(vis):
            m = vis == v
            sens = ((pred[m] == 1) & (y[m] == 1)).sum() / max((y[m] == 1).sum(), 1)
            spec = ((pred[m] == 0) & (y[m] == 0)).sum() / max((y[m] == 0).sum(), 1)
            print(f"    {v:<6} n={m.sum():4d}  acc={(pred[m] == y[m]).mean():.4f}  "
                  f"sensitivity={sens:.4f}  specificity={spec:.4f}")

        # ---- paired comparison with each CNN on the images both answered ----
        vlm_correct = pd.Series(pred == y, index=keys)
        for tag, (row, name, cpred, cdf) in cnn.items():
            common = vlm_correct.index.intersection(cdf.index)
            if len(common) < 10:
                continue
            cy = cdf.loc[common, "label"].values.astype(int)
            cp = pd.Series(cpred, index=cdf.index).loc[common].values
            cc = cp == cy
            vc = vlm_correct.loc[common].values
            b = int((cc & ~vc).sum())            # CNN right, VLM wrong
            c = int((~cc & vc).sum())            # CNN wrong, VLM right
            p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
            pair_rows.append({"VLM": model, "CNN row": row, "CNN": name, "Images compared": len(common),
                              "VLM accuracy": vc.mean(), "CNN accuracy": cc.mean(),
                              "Acc diff (VLM-CNN)": vc.mean() - cc.mean(),
                              "CNN right, VLM wrong": b, "CNN wrong, VLM right": c, "p (McNemar)": p})

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    if pair_rows:
        pairs = pd.DataFrame(pair_rows)
        pairs["p (Holm)"] = holm(pairs["p (McNemar)"].values)
        show = pairs.copy()
        for col in ["VLM accuracy", "CNN accuracy"]:
            show[col] = show[col].map(lambda v: f"{v:.4f}")
        show["Acc diff (VLM-CNN)"] = show["Acc diff (VLM-CNN)"].map(lambda v: f"{v:+.4f}")
        show["p (McNemar)"] = show["p (McNemar)"].map(fmt_p)
        show["p (Holm)"] = show["p (Holm)"].map(fmt_p)
        print("\n" + "=" * 78)
        print("VLM vs CNN (same images, accuracy at the CNN's validation-tuned threshold)")
        print("=" * 78)
        print(show.drop(columns=["CNN"]).to_string(index=False))
        print("\nNegative difference = the VLM was less accurate than that CNN. Use the Holm-adjusted "
              "p-value when claiming a significant difference.")
        pairs.to_csv(os.path.join(RESULTS_DIR, "vlm_vs_cnn.csv"), index=False)
    else:
        print("\n(No CNN prediction files found for comparison; only the VLM metrics were computed.)")

    pd.DataFrame(summary_rows).to_csv(os.path.join(RESULTS_DIR, "vlm_metrics_numeric.csv"), index=False)
    pd.DataFrame(paper_rows).to_csv(os.path.join(RESULTS_DIR, "vlm_metrics_for_paper.csv"), index=False)
    print(f"\nSaved in ./{RESULTS_DIR}: vlm_metrics_for_paper.csv, vlm_metrics_numeric.csv"
          + (", vlm_vs_cnn.csv" if pair_rows else ""))


if __name__ == "__main__":
    main()
