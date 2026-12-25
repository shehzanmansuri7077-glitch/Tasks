"""Train Task 6 Models: Nationality (UTKFace) and Facial Emotion (FER2013-enhanced)."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "1")

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image
from sklearn.model_selection import train_test_split
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
UTK_DIR = ROOT / "UTKFace"
MODEL_DIR = ROOT / "P1_models" / "task6_nat"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

NAT_CLASSES = ["African", "Indian", "Other", "United States"]
UTK_TO_NAT = {0: "United States", 1: "African", 2: "Other", 3: "Indian", 4: "Other"}
EMO_CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def train_nationality():
    tf.keras.utils.set_random_seed(42)
    rng = np.random.default_rng(42)
    buckets = {c: [] for c in NAT_CLASSES}
    for p in sorted(UTK_DIR.glob("*.jpg")):
        parts = p.name.split("_")
        if len(parts) >= 4 and parts[2].isdigit():
            r = int(parts[2])
            if r in UTK_TO_NAT:
                buckets[UTK_TO_NAT[r]].append(p)

    # Balanced cap per class from UTKFace (3,000 * 4 = 12,000 images)
    cap = min(3000, min(len(v) for v in buckets.values()))
    paths, labels = [], []
    for idx, cls in enumerate(NAT_CLASSES):
        chosen = rng.choice(buckets[cls], size=cap, replace=False)
        for p in chosen:
            paths.append(p)
            labels.append(idx)

    X = np.empty((len(paths), 96, 96, 3), dtype=np.uint8)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            X[i] = np.asarray(im.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR), dtype=np.uint8)
    y = np.asarray(labels, dtype=np.int32)

    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    print(f"[Nationality] Train={len(X_tr)}, Val={len(X_va)}, per_class_cap={cap}", flush=True)

    # Extract MobileNetV2 embeddings once (+ horizontal-flip augmentation) for ultra-fast CPU training
    base = tf.keras.applications.MobileNetV2(input_shape=(96, 96, 3), include_top=False, weights="imagenet")
    base.trainable = False
    feat_in = tf.keras.Input(shape=(96, 96, 3), dtype="float32")
    feat_x = tf.keras.applications.mobilenet_v2.preprocess_input(feat_in)
    feat_x = base(feat_x, training=False)
    feat_out = tf.keras.layers.GlobalAveragePooling2D()(feat_x)
    extractor = tf.keras.Model(feat_in, feat_out)

    print("[Nationality] Extracting MobileNetV2 embeddings...", flush=True)
    F_tr = extractor.predict(X_tr.astype(np.float32), batch_size=128, verbose=0)
    F_tr_flip = extractor.predict(X_tr[:, :, ::-1, :].astype(np.float32), batch_size=128, verbose=0)
    F_va = extractor.predict(X_va.astype(np.float32), batch_size=128, verbose=0)

    F_aug = np.concatenate([F_tr, F_tr_flip], axis=0)
    y_aug = np.concatenate([y_tr, y_tr], axis=0)

    h_in = tf.keras.Input(shape=(F_tr.shape[1],), dtype="float32")
    h = tf.keras.layers.Dropout(0.3)(h_in)
    h = tf.keras.layers.Dense(192, activation="relu")(h)
    h = tf.keras.layers.Dropout(0.25)(h)
    h_out = tf.keras.layers.Dense(len(NAT_CLASSES), activation="softmax")(h)
    head = tf.keras.Model(h_in, h_out)

    head.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                 loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cb = [
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", factor=0.5, patience=3, min_lr=1e-5),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True),
    ]
    head.fit(F_aug, y_aug, validation_data=(F_va, y_va), epochs=25, batch_size=128, callbacks=cb, verbose=2)

    # Assemble clean end-to-end 96x96 RGB -> 4-class Keras model
    e2e_in = tf.keras.Input(shape=(96, 96, 3), dtype="float32")
    e2e_feat = extractor(e2e_in, training=False)
    e2e_out = head(e2e_feat)
    e2e_model = tf.keras.Model(e2e_in, e2e_out)
    e2e_model.compile(loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    _, val_acc = e2e_model.evaluate(X_va.astype(np.float32), y_va, batch_size=128, verbose=0)
    e2e_model.save(MODEL_DIR / "nationality_mobilenetv2.keras")
    print(f"[Nationality] Val accuracy: {val_acc:.4f}", flush=True)
    return float(val_acc), len(X_tr), len(X_va)


def load_fer_split(filename: str):
    p = hf_hub_download("abhilash88/fer2013-enhanced", filename, repo_type="dataset")
    t = pq.read_table(p, columns=["pixels", "emotion"])
    pix_strs = t["pixels"].to_pylist()
    y = np.asarray(t["emotion"].to_pylist(), dtype=np.int32)
    X = np.empty((len(pix_strs), 48, 48, 1), dtype=np.float32)
    for i, s in enumerate(pix_strs):
        X[i, :, :, 0] = np.fromstring(s, sep=" ", dtype=np.float32).reshape(48, 48) / 255.0
    return X, y


def train_emotion():
    tf.keras.utils.set_random_seed(42)
    X_tr, y_tr = load_fer_split("data/train-00000-of-00001.parquet")
    X_va, y_va = load_fer_split("data/validation-00000-of-00001.parquet")
    X_te, y_te = load_fer_split("data/test-00000-of-00001.parquet")
    print(f"[Emotion] Train={len(X_tr)}, Val={len(X_va)}, Test={len(X_te)}", flush=True)

    inp = tf.keras.Input(shape=(48, 48, 1), dtype="float32")
    x = tf.keras.layers.RandomFlip("horizontal")(inp)
    for filters in (32, 64, 96, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)
        x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(len(EMO_CLASSES), activation="softmax")(x)
    model = tf.keras.Model(inp, out)

    model.compile(optimizer=tf.keras.optimizers.Adam(1.2e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cb = [
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", factor=0.5, patience=2, min_lr=1e-5),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
    ]
    model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=14, batch_size=128, callbacks=cb, verbose=2)
    _, test_acc = model.evaluate(X_te, y_te, batch_size=128, verbose=0)
    model.save(MODEL_DIR / "emotion_fer_cnn.keras")
    print(f"[Emotion] Test accuracy: {test_acc:.4f}", flush=True)
    return float(test_acc), len(X_tr), len(X_te)


def main():
    nat_acc, nat_tr, nat_va = train_nationality()
    emo_acc, emo_tr, emo_te = train_emotion()
    meta = {
        "nationality_model": {
            "dataset": "UTKFace (course dataset)",
            "classes": NAT_CLASSES,
            "train_samples": nat_tr,
            "val_samples": nat_va,
            "val_accuracy": round(nat_acc, 4),
        },
        "emotion_model": {
            "dataset": "abhilash88/fer2013-enhanced",
            "classes": EMO_CLASSES,
            "train_samples": emo_tr,
            "test_samples": emo_te,
            "test_accuracy": round(emo_acc, 4),
        },
        "age_model": "P1_private_baseline_v1/training/epoch_005.keras",
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Saved Task 6 models:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
