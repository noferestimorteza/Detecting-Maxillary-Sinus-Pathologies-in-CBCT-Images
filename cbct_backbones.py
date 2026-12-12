"""
Other backbones (ResNet50, DenseNet121, EfficientNetB0) with the SAME images, cached
preprocessing, split, class weights, two-phase training and reports as cbct_sinus_pipeline.py.

Put this file in the same folder as cbct_sinus_pipeline.py and run it from there.

Row of the results sheet  ->  settings
    M4  ResNet50 Transfer Learning                       BACKBONE="ResNet50",       USE_FEATURE=False
    M5  ResNet50 + White Area Ratio Fusion               BACKBONE="ResNet50",       USE_FEATURE=True
    M6  DenseNet121 Transfer Learning                    BACKBONE="DenseNet121",    USE_FEATURE=False
    M7  DenseNet121 + White Area Ratio Fusion            BACKBONE="DenseNet121",    USE_FEATURE=True
    M8  EfficientNetB0 Transfer Learning                 BACKBONE="EfficientNetB0", USE_FEATURE=False
    M9  EfficientNetB0 + White Area Ratio Fusion         BACKBONE="EfficientNetB0", USE_FEATURE=True
"""
import os

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import DenseNet121, EfficientNetB0, ResNet50
from tensorflow.keras.applications import densenet, efficientnet, resnet50

# shared pieces from the VGG16 pipeline (same data, split, metrics, Grad-CAM)
from cbct_sinus_pipeline import (DATA_DIR, IMG_SIZE, SEED, build_index, compile_model,
                                 load_or_cache, report, save_gradcams, split_indices)

# ============================== SETTINGS ====================================
BACKBONE = "EfficientNetB0"     # "ResNet50" | "DenseNet121" | "EfficientNetB0"
USE_FEATURE = True       # False: image only | True: + White Area Ratio fusion
EPOCHS_HEAD = 15          # epochs with the backbone frozen
EPOCHS_FT = 25            # epochs fine-tuning the last block
BATCH_SIZE = 32
EARLY_STOP_PATIENCE = 6
LR_PATIENCE = 3
OUT_DIR = "results"
# ============================================================================

# backbone -> (constructor, preprocess function, name prefixes of the last block to fine-tune)
BACKBONES = {
    "ResNet50":       (ResNet50,       resnet50.preprocess_input,     ("conv5_",)),
    "DenseNet121":    (DenseNet121,    densenet.preprocess_input,     ("conv5_",)),
    "EfficientNetB0": (EfficientNetB0, efficientnet.preprocess_input, ("block7", "top_")),
}


def build_model(backbone_name, use_feature):
    ctor, pre, _ = BACKBONES[backbone_name]
    img_in = layers.Input((IMG_SIZE, IMG_SIZE, 3), name="image")
    x = img_in
    # same augmentation as the VGG16 pipeline (active only during training)
    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomRotation(10 / 360)(x)
    x = layers.RandomTranslation(0.05, 0.05)(x)
    x = layers.RandomZoom(0.1)(x)
    x = layers.RandomContrast(0.15)(x)
    x = layers.Lambda(lambda t: pre(tf.cast(t, tf.float32)), name="backbone_preprocess")(x)

    base = ctor(include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = False
    # base.output is the last convolutional feature map: Grad-CAM uses it directly
    conv_tensor = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(conv_tensor)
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
    cam_model = Model(inputs, [conv_tensor, out])      # shares all weights with `model`
    return model, base, cam_model


def set_finetune(base, backbone_name):
    """Unfreeze the last block. BatchNorm layers stay frozen (standard practice)."""
    prefixes = BACKBONES[backbone_name][2]
    base.trainable = True
    n = 0
    for l in base.layers:
        ok = l.name.startswith(prefixes) and not isinstance(l, layers.BatchNormalization)
        l.trainable = ok
        n += int(ok and len(l.weights) > 0)
    print(f"Fine-tuning {n} layers of {backbone_name} (prefixes {prefixes})")


def main():
    tag = f"{BACKBONE.lower()}_{'feature' if USE_FEATURE else 'only'}"
    os.makedirs(OUT_DIR, exist_ok=True)

    df = build_index(DATA_DIR)
    X, R = load_or_cache(df)
    y = df["label"].values
    vis = df["vis"].values

    tr, va, te = split_indices(df)              # identical split to every other model
    print(f"train={len(tr)} val={len(va)} test={len(te)}")

    scaler = StandardScaler().fit(R[tr].reshape(-1, 1))      # fit on train only
    Rs = scaler.transform(R.reshape(-1, 1)).astype(np.float32)

    def make_inputs(idx):
        d = {"image": X[idx].astype(np.float32)}
        if USE_FEATURE:
            d["white_ratio"] = Rs[idx]
        return d

    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y[tr])
    class_weight = {0: cw[0], 1: cw[1]}
    print("class weights:", class_weight)

    model, base, cam_model = build_model(BACKBONE, USE_FEATURE)
    ckpt = os.path.join(OUT_DIR, f"{tag}.keras")
    cbs = [
        tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_auc", mode="max", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=EARLY_STOP_PATIENCE,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=LR_PATIENCE,
                                             min_lr=1e-7, verbose=1),
    ]

    # Phase 1: train the head, backbone frozen
    compile_model(model, 1e-3)
    model.fit(make_inputs(tr), y[tr], validation_data=(make_inputs(va), y[va]),
              epochs=EPOCHS_HEAD, batch_size=BATCH_SIZE,
              class_weight=class_weight, callbacks=cbs)

    # Phase 2: fine-tune the last block at a low learning rate
    set_finetune(base, BACKBONE)
    compile_model(model, 1e-5)
    model.fit(make_inputs(tr), y[tr], validation_data=(make_inputs(va), y[va]),
              epochs=EPOCHS_FT, batch_size=BATCH_SIZE,
              class_weight=class_weight, callbacks=cbs)

    model.load_weights(ckpt)                    # best checkpoint across both phases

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

    save_gradcams(cam_model, X[te], Rs[te], y[te], USE_FEATURE,
                  os.path.join(OUT_DIR, f"{tag}_gradcam"))
    print(f"\nDone. Outputs in ./{OUT_DIR}")


if __name__ == "__main__":
    main()
