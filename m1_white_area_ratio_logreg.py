"""
M1: White Area Ratio Logistic Regression (feature-only baseline)

Uses the SAME images, cached ratios, and train/val/test split as cbct_sinus_pipeline.py
by importing its functions, so M1 is directly comparable with M2-M9.

Put this file in the same folder as cbct_sinus_pipeline.py and run it from there.
DATA_DIR, ROI settings and the cache file are taken from cbct_sinus_pipeline.py.
"""
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler

from cbct_sinus_pipeline import (DATA_DIR, OUT_DIR, SEED, build_index,
                                 load_or_cache, report, split_indices)

# ============================== SETTINGS ====================================
TAG = "whitearearatio_logreg"
# ============================================================================


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    df = build_index(DATA_DIR)
    _, R = load_or_cache(df)          # R = white area ratio per image
    y = df["label"].values
    vis = df["vis"].values

    tr, va, te = split_indices(df)    # identical split to the VGG16 runs
    print(f"train={len(tr)} val={len(va)} test={len(te)}")

    # quick look at how the ratio differs between classes (training set only)
    for c, name in [(0, "No thickening"), (1, "Thickening")]:
        r = R[tr][y[tr] == c]
        print(f"{name:14s} white area ratio: mean={r.mean():.4f}  sd={r.std():.4f}  n={len(r)}")

    scaler = StandardScaler().fit(R[tr].reshape(-1, 1))      # fit on train only
    Rs = scaler.transform(R.reshape(-1, 1))

    clf = LogisticRegression(class_weight="balanced", random_state=SEED, max_iter=1000)
    clf.fit(Rs[tr], y[tr])
    print(f"\nLogistic regression: coef={clf.coef_[0][0]:.4f}  intercept={clf.intercept_[0]:.4f}")

    # threshold chosen on validation set (Youden's J), then applied once to test
    pv = clf.predict_proba(Rs[va])[:, 1]
    fpr, tpr, thr = roc_curve(y[va], pv)
    best_thr = float(thr[np.argmax(tpr - fpr)])

    pt = clf.predict_proba(Rs[te])[:, 1]
    report(y[te], pt, 0.5, f"{TAG} TEST", vis[te])
    report(y[te], pt, best_thr, f"{TAG} TEST (val-tuned threshold)", vis[te])

    pd.DataFrame({"path": df["path"].values[te], "label": y[te], "vis": vis[te],
                  "white_area_ratio": R[te], "prob": pt}).to_csv(
        os.path.join(OUT_DIR, f"{TAG}_test_predictions.csv"), index=False)
    print(f"\nDone. Outputs in ./{OUT_DIR}")


if __name__ == "__main__":
    main()
