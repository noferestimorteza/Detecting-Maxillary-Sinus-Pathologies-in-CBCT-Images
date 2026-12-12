"""
Zero-shot comparison with open-weight vision-language models (VLMs) run locally (GPU or CPU).

* Uses the SAME test images as the CNN models (same split from cbct_sinus_pipeline.py).
* Reads the models from the current folder (see MODELS_DIR); nothing is downloaded unless
  ALLOW_DOWNLOAD = True.
* By default it runs a SMALL TEST on 5 images (MAX_TEST_IMAGES = 5) and prints every answer,
  so you can check that the code works before a long run.

Put this file in the same folder as cbct_sinus_pipeline.py and run it from there.
Install (once):  pip install -U transformers accelerate pillow torch
"""
import gc
import glob
import hashlib
import os
import re
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from transformers import pipeline

from cbct_sinus_pipeline import DATA_DIR, SEED, build_index, split_indices

try:  # keep TensorFlow (imported by the pipeline) off the GPU so the VLM can use it
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
except Exception:
    pass

# ============================== SETTINGS ====================================
MODELS = [
    "google/medgemma-4b-it",        # ~8 GB RAM in bf16 on CPU
    "Qwen/Qwen3-VL-8B-Instruct",    # ~16 GB RAM in bf16 on CPU (comment out if RAM is limited)
]
MODELS_DIR = "."           # folder that contains the model folders (searched recursively)
ALLOW_DOWNLOAD = False     # True: download from Hugging Face when a model is not found locally

MAX_TEST_IMAGES = None        # small test; set to None for the whole test set (472 images)
MAX_IMAGE_SIDE = 512       # images are shrunk so the longest side is at most this (faster on CPU);
                           # state this in the paper. None = keep the original size
MAX_NEW_TOKENS = 30
LOAD_IN_4BIT = False       # GPU only; needs `pip install bitsandbytes`
OUT_DIR = "results"

SYSTEM_PROMPT = "You are an expert dental and maxillofacial radiologist."
PROMPT = (
    "This is a CBCT slice showing the maxillary sinus (or sinuses). "
    "Mucosal thickening means soft tissue lining the sinus wall that is thicker than 2 mm. "
    "Does this image show mucosal thickening? "
    'Answer ONLY with JSON in this exact form: {"label": 1} if thickening is present, '
    '{"label": 0} if there is no thickening.'
)
# ============================================================================


def find_local_model(model_id, root=MODELS_DIR):
    """Find a model folder (one that contains config.json) under `root`.
    Works for (a) a plain folder named like the model, e.g. ./medgemma-4b-it, and
    (b) the Hugging Face cache layout, e.g. ./models--google--medgemma-4b-it/snapshots/<hash>/"""
    parts = model_id.replace("\\", "/").split("/")
    name = parts[-1]
    org = parts[-2] if len(parts) > 1 else "*"
    patterns = [
        os.path.join(root, "**", f"models--{org}--{name}", "snapshots", "*", "config.json"),
        os.path.join(root, "**", name, "config.json"),
    ]
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return os.path.dirname(hits[-1])
    return None


def pick_subset(test_df, n, seed=SEED):
    """Random subset of n test images, balanced between the two classes."""
    if not n or n >= len(test_df):
        return test_df
    rng = np.random.RandomState(seed)
    pos = test_df.index[test_df["label"] == 1].to_numpy()
    neg = test_df.index[test_df["label"] == 0].to_numpy()
    n_pos = min(n // 2, len(pos))
    n_neg = min(n - n_pos, len(neg))
    take = list(rng.choice(pos, n_pos, replace=False)) + list(rng.choice(neg, n_neg, replace=False))
    return test_df.loc[sorted(take)].reset_index(drop=True)


def parse_label(text):
    """Return 1, 0, or None if the answer cannot be parsed."""
    m = re.search(r'"?label"?\s*[:=]\s*"?([01])\b', text)
    if m:
        return int(m.group(1))
    t = text.strip().lower()
    if t.startswith("yes"):
        return 1
    if t.startswith("no"):
        return 0
    return None


def load_pipeline(model_id):
    source = find_local_model(model_id)
    if source is None:
        if not ALLOW_DOWNLOAD:
            raise FileNotFoundError(
                f"Model '{model_id}' not found under '{os.path.abspath(MODELS_DIR)}'. "
                f"Expected a folder containing config.json (or models--org--name/snapshots/...). "
                f"Check MODELS_DIR, or set ALLOW_DOWNLOAD = True.")
        source = model_id
    print(f"\n#### Loading {model_id}\n     from: {os.path.abspath(source)}")

    kwargs = dict(model=source, dtype=torch.bfloat16)
    if torch.cuda.is_available():
        print("     device: GPU")
        kwargs["device_map"] = "auto"
        if LOAD_IN_4BIT:
            from transformers import BitsAndBytesConfig
            kwargs["model_kwargs"] = {"quantization_config": BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)}
    else:
        print("     device: CPU (slow; expect minutes per image)")
        kwargs["device"] = "cpu"
    return pipeline("image-text-to-text", **kwargs)


def settings_signature():
    """Short id of the settings that change the answers, so old partial results are never mixed in."""
    key = "|".join([SYSTEM_PROMPT, PROMPT, str(MAX_IMAGE_SIDE), str(MAX_NEW_TOKENS)])
    return hashlib.md5(key.encode()).hexdigest()[:8]


def load_partial(path):
    if os.path.exists(path):
        d = pd.read_csv(path, keep_default_na=False)
        return dict(zip(d["path"], d["raw_answer"].astype(str)))
    return {}


def run_model(model_id, test, tag):
    """Every answer is appended to a partial CSV as soon as it is produced, so an interrupted
    run (Ctrl+C, crash, power cut) resumes where it stopped instead of starting again."""
    partial = os.path.join(OUT_DIR, f"{tag}_zeroshot_partial_{settings_signature()}.csv")
    done = load_partial(partial)
    todo = [p for p in test["path"] if p not in done]
    print(f"{len(done)} answers already saved, {len(todo)} still to run  ({partial})")
    pipe = load_pipeline(model_id) if todo else None
    verbose = len(todo) <= 20
    t0, n_run = time.time(), 0
    for p, true in zip(test["path"], test["label"]):
        if p in done:
            continue
        img = Image.open(p).convert("RGB")
        if MAX_IMAGE_SIDE:
            img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image", "image": img},
                                         {"type": "text", "text": PROMPT}]},
        ]
        out = pipe(text=messages,
                   generate_kwargs={"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False})
        text = out[0]["generated_text"][-1]["content"]
        done[p] = text
        pd.DataFrame({"path": [p], "raw_answer": [text]}).to_csv(
            partial, mode="a", header=not os.path.exists(partial), index=False)
        n_run += 1
        sec = (time.time() - t0) / n_run
        if verbose:
            print(f"  [{n_run}/{len(todo)}] true={true} pred={parse_label(text)} ({sec:.1f}s/img) "
                  f"answer={text!r}  file={os.path.basename(p)}")
        elif n_run % 10 == 0:
            eta_h = sec * (len(todo) - n_run) / 3600
            print(f"  {n_run}/{len(todo)}  ({sec:.1f}s/img, about {eta_h:.1f} h left)")
    if pipe is not None:
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    raw = [done[p] for p in test["path"]]
    return raw, [parse_label(t) for t in raw]


def evaluate(name, y, pred, vis):
    pred = np.array([-1 if p is None else p for p in pred])
    valid = pred >= 0
    print(f"\n===== {name} =====")
    print(f"Unparseable answers: {(~valid).sum()} of {len(pred)} (excluded from the metrics)")
    y, pred, vis = y[valid], pred[valid], vis[valid]
    if len(y) == 0:
        print("No valid answers to evaluate.")
        return
    print(classification_report(y, pred, labels=[0, 1],
                                target_names=["No thickening", "Thickening"],
                                digits=4, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    print(f"Sensitivity: {tp / max(tp + fn, 1):.4f}")
    print(f"Specificity: {tn / max(tn + fp, 1):.4f}")
    print(f"Confusion matrix [[TN FP],[FN TP]]:\n{np.array([[tn, fp], [fn, tp]])}")
    print("(No AUC: the VLMs return a label, not a calibrated probability.)")
    for v in np.unique(vis):
        m = vis == v
        print(f"  subgroup {v:<5} n={m.sum():4d}  acc={(pred[m] == y[m]).mean():.4f}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = build_index(DATA_DIR)
    _, _, te = split_indices(df)                 # same test split as every other model
    test = df.iloc[te].reset_index(drop=True)
    test = pick_subset(test, MAX_TEST_IMAGES)
    y, vis = test["label"].values, test["vis"].values
    print(f"Test images used: {len(test)}  (class 1: {int(y.sum())}, class 0: {int((y == 0).sum())})")

    for model_id in MODELS:
        tag = os.path.basename(model_id.replace("\\", "/")).lower().replace(".", "")
        try:
            raw, preds = run_model(model_id, test, tag)
        except Exception as e:                   # e.g. model not found, out of memory
            print(f"!! {model_id} failed: {e}")
            continue
        evaluate(tag, y, preds, vis)
        out_csv = os.path.join(OUT_DIR, f"{tag}_zeroshot_predictions.csv")
        pd.DataFrame({"path": test["path"], "label": y, "vis": vis,
                      "pred": preds, "raw_answer": raw}).to_csv(out_csv, index=False)
        print(f"Saved: {os.path.abspath(out_csv)}")


if __name__ == "__main__":
    main()
