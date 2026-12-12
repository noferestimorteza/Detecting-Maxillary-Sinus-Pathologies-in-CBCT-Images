"""
Grad-CAM figure: where does the model look, for correct and incorrect predictions?

For each model in TAGS the script shows, for the CNN's own test predictions, example slices of
    true positive (TP), true negative (TN), false positive (FP) and false negative (FN)
each as a pair: the preprocessed slice and the same slice with the Grad-CAM heat map on top.

It rebuilds the network, loads the saved weights (results/<tag>.keras) and uses the same test
images, thresholds and cached preprocessing as the training runs. Nothing is retrained.

The heat map shows the image regions that increase the model's "mucosal thickening" score
(red = strongest influence). It is a qualitative aid, not proof that the model reasons like a
clinician. Use it to check that the model looks at the sinus and not at marks or borders.

Run from the folder that contains cbct_sinus_pipeline.py, cbct_statistics.py, cbct_cache.npz and
the results folder:     python cbct_gradcam_figure.py
Output: figures/fig_gradcam_<tag>.png and .pdf, and results/gradcam_examples_<tag>.csv
"""
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from cbct_statistics import MODELS
from cbct_sinus_pipeline import (DATA_DIR, IMG_SIZE, SEED, build_index, grad_cam,
                                 load_or_cache, split_indices)

# ============================== SETTINGS ====================================
TAGS = ["vgg16_only", "resnet50_only"]   # models to draw (any "<backbone>_only" or "<backbone>_feature")
N_PER_CATEGORY = 2          # examples per category (each example = slice + Grad-CAM)
SELECTION = "random"        # "random": fixed random pick (no cherry-picking)
                            # "confident": most confident cases of each category
RESULTS_DIR = "results"
FIG_DIR = "figures"
DPI = 300
OVERLAY_ALPHA = 0.45
CMAP = "jet"
# ============================================================================

BACKBONE_NAMES = {"vgg16": "VGG16", "resnet50": "ResNet50",
                  "densenet121": "DenseNet121", "efficientnetb0": "EfficientNetB0"}
CATEGORIES = [("TP", "True positive"), ("TN", "True negative"),
              ("FP", "False positive"), ("FN", "False negative")]

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})


def parse_tag(tag):
    backbone, kind = tag.rsplit("_", 1)
    if backbone not in BACKBONE_NAMES or kind not in ("only", "feature"):
        raise SystemExit(f"Cannot understand model tag '{tag}'")
    return backbone, kind == "feature"


def load_cam_model(tag):
    """Rebuild the network and load the best saved weights. Returns (cam_model, use_feature)."""
    backbone, use_feature = parse_tag(tag)
    if backbone == "vgg16":
        from cbct_sinus_pipeline import build_model
        model, _, cam_model = build_model(use_feature)
    else:
        from cbct_backbones import build_model
        model, _, cam_model = build_model(BACKBONE_NAMES[backbone], use_feature)
    ckpt = os.path.join(RESULTS_DIR, f"{tag}.keras")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"Saved weights not found: {ckpt}")
    model.load_weights(ckpt)
    return cam_model, use_feature


def select_examples(y, pred, prob, n, mode, seed=SEED):
    """Return {category: [row numbers]} with up to n examples per category."""
    rng = np.random.RandomState(seed)
    masks = {"TP": (y == 1) & (pred == 1), "TN": (y == 0) & (pred == 0),
             "FP": (y == 0) & (pred == 1), "FN": (y == 1) & (pred == 0)}
    out = {}
    for cat, m in masks.items():
        idx = np.where(m)[0]
        if len(idx) == 0:
            out[cat] = []
            continue
        k = min(n, len(idx))
        if mode == "confident":
            high = cat in ("TP", "FP")            # confident = far from the threshold on the predicted side
            order = idx[np.argsort(-prob[idx] if high else prob[idx])]
            out[cat] = list(order[:k])
        else:
            out[cat] = sorted(rng.choice(idx, k, replace=False).tolist())
    return out


def cam_for(cam_model, x, r, use_feature):
    inp = [x[None].astype(np.float32)]
    if use_feature:
        inp.append(np.array([[r]], dtype=np.float32))
    cam = grad_cam(cam_model, inp)[0]
    cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)
    prob = float(cam_model(inp, training=False)[1][0, 0])
    return np.clip(cam, 0, 1), prob


def plot_examples(tag, examples, images, cams, probs, labels, vis):
    n_cols = 2 * N_PER_CATEGORY
    fig, axes = plt.subplots(4, n_cols, figsize=(1.9 * n_cols, 7.6), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for r, (cat, name) in enumerate(CATEGORIES):
        for e, i in enumerate(examples[cat]):
            base = images[i][..., 1]                     # CLAHE channel of the cached input
            ax_raw, ax_cam = axes[r, 2 * e], axes[r, 2 * e + 1]
            ax_raw.axis("on"); ax_cam.axis("on")
            ax_raw.imshow(base, cmap="gray", vmin=0, vmax=255)
            ax_cam.imshow(base, cmap="gray", vmin=0, vmax=255)
            ax_cam.imshow(cams[i], cmap=CMAP, alpha=OVERLAY_ALPHA, vmin=0, vmax=1)
            ax_raw.set_title(f"p = {probs[i]:.2f}, {vis[i]}", fontsize=7.5)
            if r == 0:
                ax_cam.set_title(f"p = {probs[i]:.2f}, {vis[i]}\nGrad-CAM", fontsize=7.5)
                ax_raw.set_title(f"p = {probs[i]:.2f}, {vis[i]}\nSlice", fontsize=7.5)
            for ax in (ax_raw, ax_cam):
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
        axes[r, 0].axis("on")
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        for sp in axes[r, 0].spines.values():
            sp.set_visible(False)
        if not examples[cat]:
            axes[r, 0].text(0.5, 0.5, "no cases", ha="center", va="center", fontsize=8, color="#777777")
        axes[r, 0].set_ylabel(f"{name}\n(true: {'thickening' if cat in ('TP', 'FN') else 'none'})",
                              fontsize=9, fontweight="bold")
    fig.suptitle(f"Grad-CAM examples, {tag.replace('_', ' ')}  (selection: {SELECTION}; "
                 f"p = predicted probability of thickening)", fontsize=10, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_gradcam_{tag}.{ext}"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {FIG_DIR}/fig_gradcam_{tag}.png and .pdf")


def main():
    df = build_index(DATA_DIR)
    X, R = load_or_cache(df)
    path_to_row = {p: i for i, p in enumerate(df["path"])}
    tr = None

    for tag in TAGS:
        print(f"\n=== {tag} ===")
        pred_file = os.path.join(RESULTS_DIR, f"{tag}_test_predictions.csv")
        d = pd.read_csv(pred_file)
        rows = d["path"].map(path_to_row)
        if rows.isna().any():
            raise SystemExit("Some test images in the prediction file were not found in DATA_DIR "
                             "(different folder or computer?). Run this script on the PC used for training.")
        rows = rows.astype(int).values
        y = d["label"].values.astype(int)
        prob_csv = d["prob"].values.astype(float)
        thr = MODELS[tag][2]
        pred = (prob_csv >= thr).astype(int)

        cam_model, use_feature = load_cam_model(tag)
        if use_feature:
            if tr is None:
                tr, _, _ = split_indices(df)
            scaler = StandardScaler().fit(R[tr].reshape(-1, 1))
            Rs = scaler.transform(R.reshape(-1, 1)).astype(np.float32).ravel()
        else:
            Rs = np.zeros(len(R), dtype=np.float32)

        examples = select_examples(y, pred, prob_csv, N_PER_CATEGORY, SELECTION)
        shown = sorted({i for v in examples.values() for i in v})
        images, cams, probs = {}, {}, {}
        for i in shown:
            r = rows[i]
            cam, p_model = cam_for(cam_model, X[r], Rs[r], use_feature)
            images[i], cams[i], probs[i] = X[r], cam, prob_csv[i]
            if abs(p_model - prob_csv[i]) > 0.02:
                print(f"  WARNING: model output {p_model:.3f} differs from saved prediction "
                      f"{prob_csv[i]:.3f} for {os.path.basename(d['path'][i])}. "
                      f"Are the weights in {tag}.keras from the same run as the prediction file?")
        vis = d["vis"].values
        plot_examples(tag, examples, images, cams, probs, y, vis)

        listing = [{"Category": cat, "Path": d["path"][i], "True label": int(y[i]),
                    "Probability": round(float(prob_csv[i]), 4), "View": vis[i]}
                   for cat, _ in CATEGORIES for i in examples[cat]]
        out = os.path.join(RESULTS_DIR, f"gradcam_examples_{tag}.csv")
        pd.DataFrame(listing).to_csv(out, index=False)
        print(f"  examples listed in {out}")


if __name__ == "__main__":
    main()
