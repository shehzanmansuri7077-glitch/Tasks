"""Train Task 4 Sign Language Word Classifier on 5 distinct isolated ISL words."""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "1")

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
WORDS = ["friend", "hello", "okay", "thank_you", "water"]
DATA_DIR = ROOT / "P1_datasets" / "isl_words"
MODEL_DIR = ROOT / "P1_models" / "task4_sign"
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def list_clips():
    manifest = DATA_DIR / "manifest_5words.json"
    if manifest.exists():
        return json.loads(manifest.read_text(encoding="utf-8"))
    meta = json.loads(urllib.request.urlopen(
        "https://huggingface.co/api/datasets/Angirekula/isl-isolated-40words", timeout=20
    ).read().decode("utf-8"))
    clips = []
    word_set = set(WORDS)
    for s in meta.get("siblings", []):
        fn = s["rfilename"]
        if fn.endswith(".mp4") and "/" in fn:
            w = fn.split("/")[0]
            if w in word_set:
                clips.append({"word": w, "rfilename": fn})
    manifest.write_text(json.dumps(clips, indent=2), encoding="utf-8")
    return clips


def _download_one(item):
    fn = item["rfilename"]
    dst = DATA_DIR / "videos" / fn
    if dst.is_file() and dst.stat().st_size > 1000:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/Angirekula/isl-isolated-40words/resolve/main/{fn}"
    tmp = dst.with_suffix(".tmp")
    with urllib.request.urlopen(url, timeout=30) as resp:
        tmp.write_bytes(resp.read())
    tmp.replace(dst)
    return dst


def sample_clip_frames(video_path: Path, n_frames: int = 8) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    picked = []
    if total <= 0:
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
        if frames:
            idxs = np.linspace(int(0.22 * len(frames)), max(0, int(0.78 * len(frames)) - 1), n_frames).astype(int)
            picked = [frames[i] for i in idxs]
    else:
        idxs = np.linspace(int(0.22 * total), max(0, int(0.78 * total) - 1), n_frames).astype(int)
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, fr = cap.read()
            if ok and fr is not None:
                picked.append(fr)
        cap.release()
    out = []
    for fr in picked:
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)
        out.append(rgb)
    return out


def build_dataset():
    from concurrent.futures import ThreadPoolExecutor
    cache = DATA_DIR / "isl_frames_5words_128.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        return d["X"], d["y"], d["clip_id"]

    clips = list_clips()
    print(f"Preparing {len(clips)} ISL clips across {len(WORDS)} words...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        local_paths = list(pool.map(_download_one, clips))

    word_to_idx = {w: i for i, w in enumerate(WORDS)}
    X_list, y_list, c_list = [], [], []
    for cid, (item, local) in enumerate(zip(clips, local_paths)):
        imgs = sample_clip_frames(local, n_frames=8)
        lbl = word_to_idx[item["word"]]
        for img in imgs:
            X_list.append(img)
            y_list.append(lbl)
            c_list.append(cid)
    X = np.asarray(X_list, dtype=np.uint8)
    y = np.asarray(y_list, dtype=np.int32)
    clip_id = np.asarray(c_list, dtype=np.int32)
    np.savez_compressed(cache, X=X, y=y, clip_id=clip_id)
    return X, y, clip_id


def main():
    tf.keras.utils.set_random_seed(42)
    X, y, clip_id = build_dataset()
    unique_clips = np.unique(clip_id)
    clip_labels = np.array([y[clip_id == c][0] for c in unique_clips])
    tr_clips, va_clips = train_test_split(unique_clips, test_size=0.2, stratify=clip_labels, random_state=42)
    tr_mask = np.isin(clip_id, tr_clips)
    va_mask = np.isin(clip_id, va_clips)

    X_tr, y_tr = X[tr_mask], y[tr_mask]
    X_va, y_va = X[va_mask], y[va_mask]
    y_tr_oh = tf.keras.utils.to_categorical(y_tr, len(WORDS))
    y_va_oh = tf.keras.utils.to_categorical(y_va, len(WORDS))
    print(f"Train frames: {len(X_tr)} ({len(tr_clips)} clips), Val frames (clip-disjoint): {len(X_va)} ({len(va_clips)} clips)", flush=True)

    aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomZoom(0.08),
        tf.keras.layers.RandomTranslation(0.06, 0.06),
        tf.keras.layers.RandomContrast(0.15),
    ])
    base = tf.keras.applications.MobileNetV2(
        input_shape=(128, 128, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False

    inp = tf.keras.Input(shape=(128, 128, 3), dtype="float32")
    x = aug(inp)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(160, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    out = tf.keras.layers.Dense(len(WORDS), activation="softmax")(x)
    model = tf.keras.Model(inp, out)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    cb1 = [tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True)]
    model.fit(
        X_tr.astype(np.float32), y_tr_oh,
        validation_data=(X_va.astype(np.float32), y_va_oh),
        epochs=12, batch_size=32, callbacks=cb1, verbose=2,
    )

    # Fine-tune top 35 layers
    base.trainable = True
    for layer in base.layers[:-35]:
        layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(8e-5),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    cb2 = [
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", factor=0.5, patience=2, min_lr=1e-5),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
    ]
    model.fit(
        X_tr.astype(np.float32), y_tr_oh,
        validation_data=(X_va.astype(np.float32), y_va_oh),
        epochs=10, batch_size=32, callbacks=cb2, verbose=2,
    )

    _, val_acc = model.evaluate(X_va.astype(np.float32), y_va_oh, batch_size=32, verbose=0)
    probs = model.predict(X_va.astype(np.float32), batch_size=32, verbose=0)
    clip_correct = 0
    for c in va_clips:
        m = clip_id[va_mask] == c
        pred_c = int(np.argmax(probs[m].mean(axis=0)))
        true_c = int(y_va[m][0])
        if pred_c == true_c:
            clip_correct += 1
    clip_acc = clip_correct / len(va_clips)

    model.save(MODEL_DIR / "sign_mobilenetv2.keras")
    meta = {
        "dataset": "Angirekula/isl-isolated-40words (5-word subset)",
        "words": WORDS,
        "train_frames": int(len(X_tr)),
        "val_frames": int(len(X_va)),
        "val_frame_accuracy": round(float(val_acc), 4),
        "val_clip_accuracy": round(float(clip_acc), 4),
        "operational_window_local": "18:00 - 22:00 (6 PM - 10 PM)",
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Saved Task 4 Sign Language model:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
