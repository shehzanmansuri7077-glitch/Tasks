"""Generate rich, structured, reproducible Jupyter notebooks for Tasks 3, 4, 5, and 6."""
from __future__ import annotations

import json
from pathlib import Path


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


def save_nb(path: Path, cells: list[dict]):
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.9"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("Generated:", path.name)


def build_task3():
    return [
        md_cell("""# P1 Task 3 · Age & Emotion Detection through Voice (Male-Only Gate)

**Objective:** Build a machine learning pipeline to analyze a voice note:
1. **Male-Only Voice Gate:** If a female voice is detected, reject the input and display `"Upload male voice."`.
2. **Age & Senior Citizen Detection:** Estimate speaker age for male voices. If `age > 60`, mark as **Senior Citizen** and predict **Emotion**. If `age <= 60`, report **Age only**.
3. **GUI Integration:** Served in `P1 Studio v7.0.0` (`/voice.html`) with file upload and live microphone recording."""),
        md_cell("""## Step 1 · Dataset & Environment Setup
- **Dataset:** `CREMA-D` (`cfahlgren1/crema-d` audio shards + `VideoDemographics.csv` actor demographics).
- **Coverage:** 7,441 WAV clips at 16 kHz across 91 actors (48 male, 43 female; ages 20–74 including 5 male actors over 60) and 6 emotions (`Angry`, `Disgust`, `Fear`, `Happy`, `Neutral`, `Sad`)."""),
        code_cell("""import json, sys
from pathlib import Path
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ASSETS = Path(r"C:\\P1\\P1_assets")
ASSETS.mkdir(parents=True, exist_ok=True)
DATA_CACHE = Path(r"C:\\P1\\P1_datasets\\crema_d\\crema_features.npz")
MODEL_DIR = Path(r"C:\\P1\\P1_models\\task3_voice")
sys.path.insert(0, r"C:\\P1\\P1_App\\7.0.0")
from tasks_ml import TaskSuite

d = np.load(DATA_CACHE, allow_pickle=False)
X, sex, age, emotion, actor = d["X"], d["sex"], d["age"], d["emotion"], d["actor"]
print(f"Loaded {len(X)} clips | Features: {X.shape[1]} | Male: {(sex==1).sum()} | Female: {(sex==0).sum()} | Male >60: {((sex==1)&(age>60)).sum()}")"""),
        md_cell("""## Step 2 · Acoustic Feature Engineering (76 Features)
Each 16 kHz mono voice clip is trimmed by energy VAD and transformed into 76 features (`voice_features.py`):
- **Pitch (F0) & Voice Quality (9):** Vectorized FFT autocorrelation F0 mean, std, median, percentiles (p10/p25/p75/p90), voiced ratio, and relative jitter.
- **Spectral Statistics (14):** Spectral centroid, bandwidth, 85% rolloff, flatness, zero-crossing rate, RMS dynamic range/CV, shimmer, and low-to-high energy ratio.
- **MFCCs & Temporal Deltas (53):** 20 MFCC means, 20 MFCC stds, and 13 mean absolute delta-MFCCs."""),
        md_cell("""## Step 3 · Actor-Disjoint Training & Cross-Validation
All evaluations enforce **actor-disjoint splits** (`GroupShuffleSplit` / speaker-disjoint folds) so no speaker appears in both train and test sets."""),
        code_cell("""gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr_idx, te_idx = next(gss.split(X, sex, groups=actor))
gender_clf = make_pipeline(StandardScaler(), SVC(C=4.0, probability=True, random_state=42))
gender_clf.fit(X[tr_idx], sex[tr_idx])
g_pred = gender_clf.predict(X[te_idx])
g_acc = accuracy_score(sex[te_idx], g_pred)
print(f"Gender Gate (RBF-SVM) actor-disjoint test accuracy: {g_acc:.4f}")
print(classification_report(sex[te_idx], g_pred, target_names=["Female", "Male"]))

# Male-only subset for Age, Senior (>60), and Emotion
m_mask = sex == 1
Xm, am, em, act_m = X[m_mask], age[m_mask], emotion[m_mask], actor[m_mask]
sen_m = (am > 60).astype(int)
senior_acts = sorted(set(act_m[sen_m == 1]))
young_acts = sorted(set(act_m[sen_m == 0]))

# 5-fold actor-disjoint CV putting 1 senior male actor in each fold
sen_preds, age_preds, sen_trues, age_trues = [], [], [], []
for i, sa in enumerate(senior_acts):
    te_acts = {sa} | set(young_acts[i::5])
    te = np.isin(act_m, list(te_acts))
    tr = ~te
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000))
    lr.fit(Xm[tr], sen_m[tr])
    sen_preds.append(lr.predict(Xm[te])); sen_trues.append(sen_m[te])
    rg = make_pipeline(StandardScaler(), Ridge(alpha=50.0))
    rg.fit(Xm[tr], am[tr])
    age_preds.append(rg.predict(Xm[te])); age_trues.append(am[te])

sen_cv_acc = accuracy_score(np.concatenate(sen_trues), np.concatenate(sen_preds))
age_cv_mae = mean_absolute_error(np.concatenate(age_trues), np.concatenate(age_preds))
print(f"5-fold Actor-Disjoint Male Senior (>60) CV accuracy: {sen_cv_acc:.4f}")
print(f"5-fold Actor-Disjoint Male Age Ridge CV MAE: {age_cv_mae:.2f} years")

# Male Emotion evaluation (2 senior + 8 young held-out actors)
rng = np.random.default_rng(42)
te_actors = set(rng.choice(senior_acts, 2, replace=False)) | set(rng.choice(young_acts, 8, replace=False))
m_te = np.isin(act_m, list(te_actors)); m_tr = ~m_te
emo_clf = make_pipeline(StandardScaler(), SVC(C=4.0, probability=True, random_state=42))
emo_clf.fit(Xm[m_tr], em[m_tr])
e_pred = emo_clf.predict(Xm[m_te])
e_acc = accuracy_score(em[m_te], e_pred)
print(f"Male Emotion (RBF-SVM) actor-disjoint test accuracy: {e_acc:.4f}")
print(classification_report(em[m_te], e_pred))"""),
        md_cell("""## Step 4 · Evaluation Plots (Gender & Male Emotion Confusion Matrices)"""),
        code_cell("""fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
ConfusionMatrixDisplay.from_predictions(sex[te_idx], g_pred, display_labels=["Female", "Male"], cmap="Blues", ax=axes[0])
axes[0].set_title(f"Task 3 Gender Gate (Acc: {g_acc:.2%})")
ConfusionMatrixDisplay.from_predictions(em[m_te], e_pred, cmap="Purples", ax=axes[1], xticks_rotation=30)
axes[1].set_title(f"Task 3 Male Emotion (Acc: {e_acc:.2%})")
plt.tight_layout()
out_img = ASSETS / "task3_confusion_matrices.png"
plt.savefig(out_img, dpi=150)
plt.show()"""),
        md_cell("""## Step 5 · End-to-End Inference Logic Verification
Verify all three conditional branches using the production `TaskSuite.predict_voice()` pipeline:
1. Female voice → rejected with `"Upload male voice."`
2. Male `<= 60` → age estimate only (`emotion: None`)
3. Male `> 60` → marked Senior Citizen + emotion detected"""),
        code_cell("""import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ts = TaskSuite()
p0 = hf_hub_download("cfahlgren1/crema-d", "data/train-00000-of-00004.parquet", repo_type="dataset")
t0 = pq.read_table(p0, columns=["actor_id", "audio"])
p1 = hf_hub_download("cfahlgren1/crema-d", "data/train-00001-of-00004.parquet", repo_type="dataset")
t1 = pq.read_table(p1, columns=["actor_id", "audio"])

fem_wav = next(t0["audio"][i].as_py()["bytes"] for i in range(t0.num_rows) if t0["actor_id"][i].as_py() == "1002")
young_m_wav = next(t0["audio"][i].as_py()["bytes"] for i in range(t0.num_rows) if t0["actor_id"][i].as_py() == "1001")
sen_m_wav = next(t1["audio"][i].as_py()["bytes"] for i in range(t1.num_rows) if t1["actor_id"][i].as_py() == "1034")

print("Female test ->", ts.predict_voice(fem_wav))
print("Male <=60 test ->", ts.predict_voice(young_m_wav))
print("Senior Male (>60) test ->", ts.predict_voice(sen_m_wav))"""),
    ]


def build_task4():
    return [
        md_cell("""# P1 Task 4 · Sign Language Word Detection (6:00 PM – 10:00 PM Gate)

**Objective:** Train an ML model to recognize known sign language words, operational strictly during **6:00 PM – 10:00 PM** local time, with a GUI supporting both **Upload Image** and **Real-Time Webcam Video** (`P1 Studio v7.0.0` `/sign.html`)."""),
        md_cell("""## Step 1 · Dataset & Vocabulary Selection
- **Source:** `Angirekula/isl-isolated-40words` (Indian Sign Language isolated word videos).
- **Selected 5 High-Sample Distinct Words:** `friend` (38 clips), `hello` (36 clips), `okay` (23 clips), `thank_you` (39 clips), `water` (18 clips) — 154 clips total, 8 active mid-clip frames each (1,232 frames total).
- **Split:** Strictly **clip-disjoint** 80/20 stratified split (123 train clips / 31 validation clips) so frames from the same video never leak across splits."""),
        code_cell("""import json, sys
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

ASSETS = Path(r"C:\\P1\\P1_assets")
ASSETS.mkdir(parents=True, exist_ok=True)
MODEL_DIR = Path(r"C:\\P1\\P1_models\\task4_sign")
CACHE = Path(r"C:\\P1\\P1_datasets\\isl_words\\isl_frames_5words_128.npz")
WORDS = ["friend", "hello", "okay", "thank_you", "water"]

d = np.load(CACHE, allow_pickle=False)
X, y, clip_id = d["X"], d["y"], d["clip_id"]
unique_clips = np.unique(clip_id)
clip_labels = np.array([y[clip_id == c][0] for c in unique_clips])
tr_clips, va_clips = train_test_split(unique_clips, test_size=0.2, stratify=clip_labels, random_state=42)
va_mask = np.isin(clip_id, va_clips)
X_va, y_va = X[va_mask], y[va_mask]
print(f"Dataset frames: {len(X)} | Train clips: {len(tr_clips)} | Val clips: {len(va_clips)} ({len(X_va)} frames)")"""),
        md_cell("""## Step 2 · MobileNetV2 Evaluation on Clip-Disjoint Validation Set
Load the trained `sign_mobilenetv2.keras` model (fine-tuned with horizontal flip, zoom, translation, contrast augmentation, and label smoothing) and measure both frame-level and clip-averaged accuracy."""),
        code_cell("""model = tf.keras.models.load_model(str(MODEL_DIR / "sign_mobilenetv2.keras"), compile=False)
probs = np.asarray(model.predict(X_va.astype(np.float32), batch_size=32, verbose=0))
frame_preds = np.argmax(probs, axis=1)
frame_acc = float(np.mean(frame_preds == y_va))

clip_preds, clip_trues = [], []
for c in va_clips:
    m = clip_id[va_mask] == c
    clip_preds.append(int(np.argmax(probs[m].mean(axis=0))))
    clip_trues.append(int(y_va[m][0]))
clip_preds = np.array(clip_preds)
clip_trues = np.array(clip_trues)
clip_acc = float(np.mean(clip_preds == clip_trues))

print(f"Clip-disjoint Frame Accuracy: {frame_acc:.4f}")
print(f"Clip-disjoint Clip Accuracy:  {clip_acc:.4f}")
print("\\nClassification Report (Clip-Level):")
print(classification_report(clip_trues, clip_preds, target_names=WORDS, zero_division=0))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
ConfusionMatrixDisplay.from_predictions(y_va, frame_preds, display_labels=WORDS, cmap="Blues", ax=axes[0], xticks_rotation=25)
axes[0].set_title(f"Frame-Level Val (Acc: {frame_acc:.2%})")
ConfusionMatrixDisplay.from_predictions(clip_trues, clip_preds, display_labels=WORDS, cmap="Greens", ax=axes[1], xticks_rotation=25)
axes[1].set_title(f"Clip-Level Val (Acc: {clip_acc:.2%})")
plt.tight_layout()
plt.savefig(ASSETS / "task4_confusion_matrices.png", dpi=150)
plt.show()"""),
        md_cell("""## Step 3 · Operational Time-Gate Verification (6:00 PM – 10:00 PM)
Verify that `TaskSuite.sign_window_status()` enforces the `18:00 <= hour < 22:00` local operational schedule."""),
        code_cell("""sys.path.insert(0, r"C:\\P1\\P1_App\\7.0.0")
from tasks_ml import TaskSuite

for hour, label in [(10, "10:00 AM"), (17, "5:00 PM"), (18, "6:00 PM"), (20, "8:00 PM"), (22, "10:00 PM")]:
    st = TaskSuite.sign_window_status(datetime(2026, 12, 22, hour, 0, 0))
    print(f"{label} -> operational={st['operational']} | window={st['window']}")"""),
    ]


def build_task5():
    return [
        md_cell("""# P1 Task 5 · Car Colour & Traffic Signal Detection

**Objective:** Detect vehicles and people at a traffic signal, predict each car's colour, draw a **Red rectangle for Blue cars** and **Blue rectangles for other colour cars**, and display the car & people counts in a GUI with input image preview (`P1 Studio v7.0.0` `/traffic.html`)."""),
        md_cell("""## Step 1 · Dataset & Feature Engineering
- **Vehicle & Person Detector:** `yolov8n.onnx` (COCO classes `0=person`, `2=car`, `5=bus`, `7=truck`).
- **Car Colour Dataset:** `duyan2803/vqa-cars-balanced-color` (`1,635` labeled vehicle images mapped across 8 exterior colour classes: `Black`, `Blue`, `Brown/Beige`, `Green`, `Grey/Silver`, `Red`, `White`, `Yellow/Orange`).
- **Features:** 44-dim HSV/Lab/RGB body-region colour signature (18-bin saturation-weighted Hue histogram, Saturation/Value/Lab quantiles, chromatic fraction flags, and central RGB medians)."""),
        code_cell("""import sys
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from huggingface_hub import hf_hub_download
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

ASSETS = Path(r"C:\\P1\\P1_assets")
ASSETS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, r"C:\\P1\\P1_scripts")
from train_task5_car import map_car_color, extract_car_color_features

p = hf_hub_download("duyan2803/vqa-cars-balanced-color", "balanced_color.parquet", repo_type="dataset")
t = pq.read_table(p, columns=["Exterior color", "image_list"])

X_list, y_list = [], []
for raw_c, raw_b in zip(t["Exterior color"].to_pylist(), t["image_list"].to_pylist()):
    lbl = map_car_color(raw_c)
    if lbl is None:
        continue
    bgr = cv2.imdecode(np.frombuffer(raw_b, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        continue
    hh, ww = bgr.shape[:2]
    crop = bgr[int(0.15 * hh):int(0.85 * hh), int(0.10 * ww):int(0.90 * ww)]
    X_list.append(extract_car_color_features(crop))
    y_list.append(lbl)

X = np.vstack(X_list).astype(np.float32)
y = np.asarray(y_list)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
clf = HistGradientBoostingClassifier(max_iter=250, max_depth=6, learning_rate=0.06, random_state=42)
clf.fit(X_tr, y_tr)
pred = clf.predict(X_te)

acc_8 = accuracy_score(y_te, pred)
acc_blue = accuracy_score(y_te == "Blue", pred == "Blue")
print(f"Samples: {len(y)} (Train: {len(X_tr)}, Test: {len(X_te)})")
print(f"8-Class Colour Accuracy:    {acc_8:.4f}")
print(f"Blue-vs-Other Accuracy:     {acc_blue:.4f}")
print(classification_report(y_te, pred, zero_division=0))"""),
        md_cell("""## Step 2 · Confusion Matrix & Blue-vs-Other Verification"""),
        code_cell("""fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ConfusionMatrixDisplay.from_predictions(y_te, pred, cmap="Blues", ax=axes[0], xticks_rotation=35)
axes[0].set_title(f"Task 5: 8-Class Car Colour (Acc: {acc_8:.2%})")
ConfusionMatrixDisplay.from_predictions(y_te == "Blue", pred == "Blue", display_labels=["Other", "Blue"], cmap="Reds", ax=axes[1])
axes[1].set_title(f"Blue vs Other Rule (Acc: {acc_blue:.2%})")
plt.tight_layout()
plt.savefig(ASSETS / "task5_confusion_matrices.png", dpi=150)
plt.show()"""),
        md_cell("""## Step 3 · Live Traffic Pipeline Check (Rectangle Colour & People Count)
Verify `TaskSuite.predict_traffic()` assigns `rect_color="red"` to Blue cars and `rect_color="blue"` to non-Blue cars, and detects people present."""),
        code_cell("""sys.path.insert(0, r"C:\\P1\\P1_App\\7.0.0")
from tasks_ml import TaskSuite

ts = TaskSuite()
cols = t["Exterior color"].to_pylist()
imgs = t["image_list"].to_pylist()
for i, c in enumerate(cols):
    if "blue" in c.lower():
        res_b = ts.predict_traffic(imgs[i])
        if res_b["blue_car_count"] >= 1:
            print("Blue car sample ->", {k: res_b[k] for k in ("car_count", "blue_car_count", "other_car_count", "people_count")})
            print("  First car box rule:", res_b["cars"][0])
            break
red_i = next(i for i, c in enumerate(cols) if c == "red")
res_r = ts.predict_traffic(imgs[red_i])
print("Red car sample ->", {k: res_r[k] for k in ("car_count", "blue_car_count", "other_car_count", "people_count")})
print("  First car box rule:", res_r["cars"][0])"""),
    ]


def build_task6():
    return [
        md_cell("""# P1 Task 6 · Nationality, Emotion, Age & Dress Colour Detection

**Objective:** Predict a person's **Nationality** and **Emotion** from an uploaded image, and apply strict conditional outputs:
- **Indian:** Nationality + Emotion + Age + Dress Colour
- **United States:** Nationality + Emotion + Age
- **African:** Nationality + Emotion + Dress Colour
- **Other:** Nationality + Emotion only"""),
        md_cell("""## Step 1 · Models & Datasets (Built on Course `UTKFace` Baseline)
1. **Nationality (`nationality_mobilenetv2.keras`):** Trained on **12,000 balanced portraits** (`3,000` per class: `African`, `Indian`, `Other`, `United States`) from the course `C:\\P1\\UTKFace` dataset (`10,200` train / `1,800` val).
2. **Emotion (`emotion_fer_cnn.keras`):** 4-block BatchNorm CNN trained on `abhilash88/fer2013-enhanced` (`25,117` train / `5,380` val / `5,390` test across 7 emotions).
3. **Age (`epoch_005.keras`):** Reuses the verified course baseline age head.
4. **Dress Colour:** Extracts upper-torso ROI below the detected face and applies 2-cluster K-Means + HSV classification."""),
        code_cell("""import json, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from PIL import Image
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
import tensorflow as tf

ASSETS = Path(r"C:\\P1\\P1_assets")
ASSETS.mkdir(parents=True, exist_ok=True)
MODEL_DIR = Path(r"C:\\P1\\P1_models\\task6_nat")
UTK_DIR = Path(r"C:\\P1\\UTKFace")

NAT_CLASSES = ["African", "Indian", "Other", "United States"]
UTK_TO_NAT = {0: "United States", 1: "African", 2: "Other", 3: "Indian", 4: "Other"}
EMO_CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# Reconstruct exact balanced UTKFace validation split (seed=42)
rng = np.random.default_rng(42)
buckets = {c: [] for c in NAT_CLASSES}
for p in sorted(UTK_DIR.glob("*.jpg")):
    parts = p.name.split("_")
    if len(parts) >= 4 and parts[2].isdigit() and int(parts[2]) in UTK_TO_NAT:
        buckets[UTK_TO_NAT[int(parts[2])]].append(p)
cap = min(3000, min(len(v) for v in buckets.values()))
paths, labels = [], []
for idx, cls in enumerate(NAT_CLASSES):
    for p in rng.choice(buckets[cls], size=cap, replace=False):
        paths.append(p); labels.append(idx)
_, p_va, _, y_nat_va = train_test_split(paths, np.asarray(labels), test_size=0.15, stratify=labels, random_state=42)
X_nat_va = np.empty((len(p_va), 96, 96, 3), dtype=np.float32)
for i, p in enumerate(p_va):
    with Image.open(p) as im:
        X_nat_va[i] = np.asarray(im.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR), dtype=np.float32)

nat_model = tf.keras.models.load_model(str(MODEL_DIR / "nationality_mobilenetv2.keras"), compile=False)
nat_pred = np.argmax(nat_model.predict(X_nat_va, batch_size=128, verbose=0), axis=1)
nat_acc = accuracy_score(y_nat_va, nat_pred)
print(f"UTKFace Nationality Val Accuracy: {nat_acc:.4f}")
print(classification_report(y_nat_va, nat_pred, target_names=NAT_CLASSES))"""),
        md_cell("""## Step 2 · FER2013-Enhanced Emotion CNN Test Evaluation (5,390 Held-Out Images)"""),
        code_cell("""p_te = hf_hub_download("abhilash88/fer2013-enhanced", "data/test-00000-of-00001.parquet", repo_type="dataset")
t_te = pq.read_table(p_te, columns=["pixels", "emotion"])
y_emo_te = np.asarray(t_te["emotion"].to_pylist(), dtype=np.int32)
pix = t_te["pixels"].to_pylist()
X_emo_te = np.empty((len(pix), 48, 48, 1), dtype=np.float32)
for i, s in enumerate(pix):
    X_emo_te[i, :, :, 0] = np.fromstring(s, sep=" ", dtype=np.float32).reshape(48, 48) / 255.0

emo_model = tf.keras.models.load_model(str(MODEL_DIR / "emotion_fer_cnn.keras"), compile=False)
emo_pred = np.argmax(emo_model.predict(X_emo_te, batch_size=128, verbose=0), axis=1)
emo_acc = accuracy_score(y_emo_te, emo_pred)
print(f"FER2013 Emotion Test Accuracy: {emo_acc:.4f}")
print(classification_report(y_emo_te, emo_pred, target_names=EMO_CLASSES, zero_division=0))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ConfusionMatrixDisplay.from_predictions(y_nat_va, nat_pred, display_labels=NAT_CLASSES, cmap="Blues", ax=axes[0], xticks_rotation=20)
axes[0].set_title(f"Nationality Val (Acc: {nat_acc:.2%})")
ConfusionMatrixDisplay.from_predictions(y_emo_te, emo_pred, display_labels=EMO_CLASSES, cmap="Purples", ax=axes[1], xticks_rotation=25)
axes[1].set_title(f"Emotion FER2013 Test (Acc: {emo_acc:.2%})")
plt.tight_layout()
plt.savefig(ASSETS / "task6_confusion_matrices.png", dpi=150)
plt.show()"""),
        md_cell("""## Step 3 · Conditional Output Rules Verification
Verify `TaskSuite.predict_nationality()` returns only the permitted fields for each nationality group."""),
        code_cell("""sys.path.insert(0, r"C:\\P1\\P1_App\\7.0.0")
from tasks_ml import TaskSuite

ts = TaskSuite()
for r_id in (3, 0, 1, 2):
    sample = sorted(UTK_DIR.glob(f"28_0_{r_id}_*.jpg"))[0]
    res = ts.predict_nationality(sample.read_bytes())
    print(f"UTK race={r_id} ->", {k: res[k] for k in ("nationality", "emotion", "age", "dress_color", "displayed_fields")})"""),
    ]


def main():
    root = Path(r"C:\P1")
    save_nb(root / "P1_Task3_Voice_Train.ipynb", build_task3())
    save_nb(root / "P1_Task4_Sign_Train.ipynb", build_task4())
    save_nb(root / "P1_Task5_CarColor_Train.ipynb", build_task5())
    save_nb(root / "P1_Task6_Nationality_Emotion_Train.ipynb", build_task6())


if __name__ == "__main__":
    main()
