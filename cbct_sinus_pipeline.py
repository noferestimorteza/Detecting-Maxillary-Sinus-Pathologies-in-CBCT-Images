"""
CBCT maxillary sinus mucosal-thickening classifier
VGG16 (transfer learning) + auxiliary white-area-ratio feature

Edit the SETTINGS block below, then run the file in VSCode.
Expected folders inside DATA_DIR (case-insensitive, edit FOLDERS if yours differ):
    WITH MUCOSAL, WITH LEFT, WITH RIGHT, WITHOUT MUCOSAL, WITHOUT LEFT, WITHOUT RIGHT
"""
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input

# ============================== SETTINGS ====================================
DATA_DIR = "."            # folder that contains the six class folders
USE_FEATURE = False        # True: VGG16 + white-area ratio | False: VGG16 only (ablation)
EPOCHS_HEAD = 15         # epochs with VGG16 frozen
EPOCHS_FT = 25            # epochs fine-tuning block5
BATCH_SIZE = 32
EARLY_STOP_PATIENCE = 6   # stop a phase if validation AUC does not improve for this many epochs
LR_PATIENCE = 3           # halve the learning rate if validation loss stalls this many epochs
OUT_DIR = "results"       # where models, predictions and Grad-CAM images are saved
CACHE_FILE = "cbct_cache.npz"   # delete this file whenever you change preprocessing
# ============================================================================

SEED = 42
IMG_SIZE = 224
np.random.seed(SEED)
tf.random.set_seed(SEED)

# folder name -> (label, visibility)
FOLDERS = {
    "WITH MUCOSAL":    (1, "both"),
    "WITH LEFT":       (1, "left"),
    "WITH RIGHT":      (1, "right"),
    "WITHOUT MUCOSAL": (0, "both"),
    "WITHOUT LEFT":    (0, "left"),
    "WITHOUT RIGHT":   (0, "right"),
}
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Circular ROI for the white-area ratio, as fractions of the cropped image.
# ADJUST these to match your "predefined black circular region".
ROI_CENTER = (0.5, 0.5)   # (x, y) fraction of width/height
ROI_RADIUS = 0.35         # fraction of min(h, w)


# ----------------------------------------------------------------------------
# 1. Preprocessing
# ----------------------------------------------------------------------------
def remove_color_annotations(bgr):
    """Inpaint coloured marks (ruler lines, text, arrows). CBCT is grayscale,
    so any strongly saturated pixel is treated as an annotation."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = (hsv[..., 1] > 80).astype(np.uint8) * 255
    if mask.sum() == 0:
        return bgr
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.inpaint(bgr, mask, 3, cv2.INPAINT_TELEA)


def auto_crop(gray, thr=15, margin=4):
    """Remove black borders around the useful image area."""
    ys, xs = np.where(gray > thr)
    if len(ys) == 0:
        return gray
    y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin, gray.shape[0])
    x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin, gray.shape[1])
    return gray[y0:y1, x0:x1]


def white_area_ratio(gray):
    """Ratio of white pixels (Otsu threshold) inside a circular ROI.
    Computed on the original-resolution crop, before resizing."""
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yy, xx = np.ogrid[:h, :w]
    cx, cy = ROI_CENTER[0] * w, ROI_CENTER[1] * h
    r = ROI_RADIUS * min(h, w)
    roi = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    return float((bw[roi] == 255).sum() / max(roi.sum(), 1))


def pad_resize(img, size=IMG_SIZE):
    """Resize keeping aspect ratio, then pad (black) to size x size."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = max(int(round(h * s)), 1), max(int(round(w * s)), 1)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    out = cv2.resize(img, (nw, nh), interpolation=interp)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas = np.zeros((size, size) + img.shape[2:], dtype=img.dtype)
    canvas[top:top + nh, left:left + nw] = out
    return canvas


def preprocess_image(path):
    """Returns (uint8 image [224,224,3], white_ratio)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot read {path}")
    bgr = remove_color_annotations(bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = auto_crop(gray)

    ratio = white_area_ratio(gray)                       # original resolution

    den = cv2.GaussianBlur(gray, (3, 3), 0)              # light denoising
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(den)
    lo, hi = np.percentile(den, (5, 95))                 # soft-tissue style window
    win = np.clip((den.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)

    stacked = np.stack([den, clahe, win], axis=-1)       # 3 informative channels
    return pad_resize(stacked), ratio


# ----------------------------------------------------------------------------
# 2. Dataset indexing, caching, splitting
# ----------------------------------------------------------------------------
def get_patient_id(path):
    """PLACEHOLDER. Return a patient identifier so the same patient never lands in
    both train and test. Replace with real logic (e.g. parse the filename).
    Default: every image is its own group (NO leakage protection)."""
    return path.stem


def build_index(data_dir):
    rows = []
    lookup = {k.lower(): v for k, v in FOLDERS.items()}
    for d in Path(data_dir).iterdir():
        if d.is_dir() and d.name.lower() in lookup:
            label, vis = lookup[d.name.lower()]
            for f in sorted(d.iterdir()):
                if f.suffix.lower() in EXTS:
                    rows.append(dict(path=str(f), label=label, vis=vis,
                                     patient=get_patient_id(f)))
    df = pd.DataFrame(rows)
    df["strata"] = df["label"].astype(str) + "_" + df["vis"]
    print(df.groupby(["label", "vis"]).size().unstack(fill_value=0), "\n")
    return df


def load_or_cache(df, cache=CACHE_FILE):
    if os.path.exists(cache):
        z = np.load(cache)
        if len(z["X"]) == len(df):
            return z["X"], z["R"]
    X, R = [], []
    for i, p in enumerate(df["path"]):
        img, r = preprocess_image(p)
        X.append(img); R.append(r)
        if (i + 1) % 500 == 0:
            print(f"  preprocessed {i + 1}/{len(df)}")
    X, R = np.stack(X).astype(np.uint8), np.array(R, dtype=np.float32)
    np.savez_compressed(cache, X=X, R=R)
    return X, R


def split_indices(df, test_frac=0.15, val_frac=0.15):
    """Stratified (class x visibility), group-aware train/val/test split."""
    def one_split(idx, frac):
        n = int(round(1 / frac))
        sgkf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SEED)
        sub = df.iloc[idx]
        rest, held = next(sgkf.split(sub, sub["strata"], sub["patient"]))
        return idx[rest], idx[held]

    all_idx = np.arange(len(df))
    trainval, test = one_split(all_idx, test_frac)
    train, val = one_split(trainval, val_frac / (1 - test_frac))
    return train, val, test


# ----------------------------------------------------------------------------
# 3. Model
# ----------------------------------------------------------------------------
def build_model(use_feature=True):
    img_in = layers.Input((IMG_SIZE, IMG_SIZE, 3), name="image")
    x = img_in
    # augmentation (active only during training)
    x = layers.RandomFlip("horizontal")(x)   # left<->right; state this in the paper
    x = layers.RandomRotation(10 / 360)(x)
    x = layers.RandomTranslation(0.05, 0.05)(x)
    x = layers.RandomZoom(0.1)(x)
    x = layers.RandomContrast(0.15)(x)
    x = layers.Lambda(lambda t: preprocess_input(tf.cast(t, tf.float32)),
                      name="vgg_preprocess")(x)

    # chain VGG16 layers directly (not nested) so Grad-CAM can reach block5_conv3
    vgg = VGG16(include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    conv_tensor = None
    for l in vgg.layers[1:]:
        l.trainable = False
        x = l(x)
        if l.name == "block5_conv3":
            conv_tensor = x          # tensor inside THIS model's graph (for Grad-CAM)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)

    inputs = [img_in]
    if use_feature:
        feat_in = layers.Input((1,), name="white_ratio")
        f = layers.Dense(16, activation="relu")(feat_in)
        x = layers.Concatenate()([x, f])
        inputs.append(feat_in)

    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid", name="prob")(x)
    model = Model(inputs, out)
    cam_model = Model(inputs, [conv_tensor, out])   # shares all weights with `model`
    return model, vgg, cam_model


def set_finetune(model, vgg, from_block="block5"):
    for l in vgg.layers[1:]:
        model.get_layer(l.name).trainable = l.name.startswith(from_block)


def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc"),
                 tf.keras.metrics.Recall(name="recall"),
                 tf.keras.metrics.Precision(name="precision")])


# ----------------------------------------------------------------------------
# 4. Grad-CAM
# ----------------------------------------------------------------------------
def grad_cam(cam_model, inputs):
    with tf.GradientTape() as tape:
        conv, pred = cam_model(inputs, training=False)
        loss = pred[:, 0]
    grads = tape.gradient(loss, conv)
    w = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv * w[:, None, None, :], axis=-1))
    cam = cam / (tf.reduce_max(cam, axis=(1, 2), keepdims=True) + 1e-8)
    return cam.numpy()


def save_gradcams(cam_model, X, R, y, use_feature, out_dir, n=12):
    os.makedirs(out_dir, exist_ok=True)
    idx = np.random.RandomState(SEED).choice(len(X), min(n, len(X)), replace=False)
    for i in idx:
        inp = [X[i:i + 1].astype(np.float32)]
        if use_feature:
            inp.append(R[i:i + 1])
        cam = cv2.resize(grad_cam(cam_model, inp)[0], (IMG_SIZE, IMG_SIZE))
        heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        base = cv2.cvtColor(X[i][..., 1], cv2.COLOR_GRAY2BGR)
        cv2.imwrite(os.path.join(out_dir, f"cam_{i}_y{int(y[i])}.png"),
                    cv2.addWeighted(base, 0.6, heat, 0.4, 0))


# ----------------------------------------------------------------------------
# 5. Evaluation
# ----------------------------------------------------------------------------
def report(y, p, thr, name, vis=None):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    print(f"\n===== {name} (threshold={thr:.3f}) =====")
    print(classification_report(y, pred, target_names=["No thickening", "Thickening"], digits=4))
    print(f"AUC-ROC:     {roc_auc_score(y, p):.4f}")
    print(f"Sensitivity: {tp / max(tp + fn, 1):.4f}")
    print(f"Specificity: {tn / max(tn + fp, 1):.4f}")
    print(f"Confusion matrix [[TN FP],[FN TP]]:\n{np.array([[tn, fp], [fn, tp]])}")
    if vis is not None:
        for v in np.unique(vis):
            m = vis == v
            if len(np.unique(y[m])) == 2:
                print(f"  subgroup {v:<5} n={m.sum():4d}  acc={(pred[m] == y[m]).mean():.4f}  "
                      f"AUC={roc_auc_score(y[m], p[m]):.4f}")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    use_feature = USE_FEATURE
    tag = "vgg16_feature" if use_feature else "vgg16_only"
    os.makedirs(OUT_DIR, exist_ok=True)

    df = build_index(DATA_DIR)
    X, R = load_or_cache(df)
    y = df["label"].values
    vis = df["vis"].values

    tr, va, te = split_indices(df)
    print(f"train={len(tr)} val={len(va)} test={len(te)}")

    scaler = StandardScaler().fit(R[tr].reshape(-1, 1))      # fit on train only
    Rs = scaler.transform(R.reshape(-1, 1)).astype(np.float32)

    def make_inputs(idx):
        d = {"image": X[idx].astype(np.float32)}
        if use_feature:
            d["white_ratio"] = Rs[idx]
        return d

    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y[tr])
    class_weight = {0: cw[0], 1: cw[1]}
    print("class weights:", class_weight)

    model, vgg, cam_model = build_model(use_feature)
    ckpt = os.path.join(OUT_DIR, f"{tag}.keras")
    cbs = [
        tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_auc", mode="max", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=EARLY_STOP_PATIENCE,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=LR_PATIENCE,
                                             min_lr=1e-7, verbose=1),
    ]

    # Phase 1: train the head, VGG16 frozen
    compile_model(model, 1e-3)
    model.fit(make_inputs(tr), y[tr], validation_data=(make_inputs(va), y[va]),
              epochs=EPOCHS_HEAD, batch_size=BATCH_SIZE,
              class_weight=class_weight, callbacks=cbs)

    # Phase 2: fine-tune block5, low LR
    set_finetune(model, vgg, "block5")
    compile_model(model, 1e-5)
    model.fit(make_inputs(tr), y[tr], validation_data=(make_inputs(va), y[va]),
              epochs=EPOCHS_FT, batch_size=BATCH_SIZE,
              class_weight=class_weight, callbacks=cbs)

    # make sure the best checkpoint (highest val AUC across both phases) is used for testing
    model.load_weights(ckpt)

    # threshold chosen on validation set (Youden's J), then applied once to test
    pv = model.predict(make_inputs(va), batch_size=BATCH_SIZE).ravel()
    fpr, tpr, thr = roc_curve(y[va], pv)
    best_thr = float(thr[np.argmax(tpr - fpr)])

    pt = model.predict(make_inputs(te), batch_size=BATCH_SIZE).ravel()
    report(y[te], pt, 0.5, f"{tag} TEST", vis[te])
    report(y[te], pt, best_thr, f"{tag} TEST (val-tuned threshold)", vis[te])

    pd.DataFrame({"path": df["path"].values[te], "label": y[te],
                  "vis": vis[te], "prob": pt}).to_csv(
        os.path.join(OUT_DIR, f"{tag}_test_predictions.csv"), index=False)

    save_gradcams(cam_model, X[te], Rs[te], y[te], use_feature,
                  os.path.join(OUT_DIR, f"{tag}_gradcam"))
    print(f"\nDone. Outputs in ./{OUT_DIR}")


if __name__ == "__main__":
    main()