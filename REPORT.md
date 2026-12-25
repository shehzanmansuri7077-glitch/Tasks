# P1 Studio v7.0.0 — Complete Internship Technical Report

**Project:** Real-Time Age, Gender & Multimodal Internship Extensions (`C:\P1`)  
**Course Baseline:** Dual-head 128×128 grayscale CNN trained on `UTKFace` (`P1_private_baseline_v1/training/epoch_005.keras`)  
**Unified Application:** `P1 Studio v7.0.0` (`Start P1 v7.0.0.cmd` → `P1_App/7.0.0/studio.py`)  

---

## 1. Architecture Overview & Baseline Continuity

Rather than creating an unrelated standalone project, all six internship tasks extend the original **P1 Course Baseline** (`P1_Train_LowRAM.ipynb`) inside one repository and one local web studio (`P1 Studio v7.0.0`):

1. **Shared Course Checkpoint (`epoch_005.keras`):** 5,107,458-parameter Functional Keras CNN taking a `128×128×1` float32 grayscale face crop and outputting `gender_out` (sigmoid) and `age_out` (ReLU). Evaluated on `2,215` held-out `UTKFace` validation images (`epoch_005.json`):
   - **Gender Accuracy:** `85.19%` (vs. `51.11%` majority baseline)
   - **Age MAE:** `7.69` years (vs. `14.88` years median baseline)
2. **Local Inference Server (`P1_App/7.0.0/studio.py`):** Serves all six task GUIs over `http://127.0.0.1:<port>/` with strict session-token (`X-P1`), same-origin, and Content-Security-Policy isolation. Tasks 1 and 2 run on a dedicated CPU worker (`CPUModel`) verified against the Keras checkpoint on synthetic test probes at startup; Tasks 3–6 run via `tasks_ml.py`.

---

## 2. Step-by-Step Task Implementations & Results

### Task 1 · Long Hair Identification (`/portrait.html`)
- **Rule Implemented (`route(age, label, hair)`):**
  - If estimated `age` is **between 20 and 30 inclusive** (`20 <= age <= 30`): visible hair length decides the displayed output (`Long` → Female, `Short` → Male, `Unclear` → flagged for review), overriding the biological model label even if the underlying person is male with long hair or female with short hair.
  - If `age < 20` or `age > 30`: preserves the original baseline CNN `gender_out` prediction regardless of hair length.
- **Pipeline:** Frontal face detection via OpenCV Haar cascade (with interactive manual face-box fallback) → `128×128` grayscale crop → `CPUModel` age/gender inference → multi-scale crown-to-shoulder colour-continuity hair analysis (`inspectHair()` / `hairCheck()` / `exposedSides()`).
- **GUI:** Photo upload, live webcam, and video playback with bounding-box overlay, raw vs. routed label display, and manual review selector.

---

### Task 2 · Senior Citizen Identification (`/index.html`)
- **Rule Implemented:**
  - Processes multi-person webcam or uploaded video frames (up to 8 largest frontal faces per frame).
  - Predicts age and gender for each detected person using `epoch_005.keras` / `CPUModel`.
  - Any visitor with `age > 60` is marked **`Senior` (`Yes`)** and counted separately in the **Over 60** counter.
- **Visitor Deduplication & CSV Export (`save_visits()`):**
  - Tracks returning visitors across frames using local appearance + clothing cues (`VisitBook`) automatically without pausing playback with confirmation prompts (`Pause on first clip` is unchecked by default), so each visitor receives one confirmed row.
  - Exports verified UTF-8-BOM CSV logs (Excel-compatible) to `C:\P1\P1_private_visits\` containing `visit_id`, `age_estimate_years`, `gender_model_label`, `senior_over_60`, `visit_time`, `elapsed`, `time_basis`, `source`, and `model_label_review`.

---

### Task 3 · Age & Emotion Detection through Voice (`/voice.html`)
- **Notebook:** [`P1_Task3_Voice_Train.ipynb`](P1_Task3_Voice_Train.ipynb) | **Script:** [`P1_scripts/train_task3_voice.py`](P1_scripts/train_task3_voice.py)
- **Dataset:** `CREMA-D` (`cfahlgren1/crema-d` paired with `VideoDemographics.csv`): **7,441** 16 kHz WAV clips across 91 actors (`3,930` male, `3,511` female, `410` male senior `> 60`, ages `20–74`, 6 emotions).
- **Step-by-Step Pipeline (`voice_features.py`):**
  1. Browser decodes any uploaded audio (`.wav`, `.mp3`, `.webm`, `.ogg`, `.m4a`) or live microphone recording via `AudioContext` + `OfflineAudioContext` into 16 kHz mono PCM WAV.
  2. Energy-based VAD trims silence; `extract_features()` computes **76 acoustic features**: 9 pitch/F0 statistics (vectorized FFT autocorrelation + jitter), 14 spectral/energy statistics (centroid, bandwidth, 85% rolloff, flatness, ZCR, shimmer, low-to-high energy ratio), 40 MFCC mean/std features, and 13 delta-MFCC features.
  3. **Male-Only Gate (`gender_model.joblib`, RBF-SVM):** Rejects female voices immediately with the exact message **`"Upload male voice."`**.
  4. **Age & Senior Branch (`age_model.joblib` Ridge + `senior_model.joblib` Balanced LogisticRegression):**
     - If `age > 60` (or calibrated senior voice probability `>= 0.68`): marks **Senior Citizen** and runs **`emotion_model.joblib`** (6-class RBF-SVM: `Angry`, `Disgust`, `Fear`, `Happy`, `Neutral`, `Sad`).
     - If `age <= 60`: displays **Age only** (`emotion = None`).
- **Actor-Disjoint Evaluation (unseen speakers):**
  - Voice Gender Gate: **`91.82%`** accuracy
  - Male Senior (`> 60`) 5-fold CV: **`77.00%`** accuracy
  - Male Age 5-fold CV: **`12.17` years MAE**
  - Male 6-Class Emotion: **`53.41%`** accuracy
- **Evaluation Visual:** ![Task 3 Confusion Matrices](P1_assets/task3_confusion_matrices.png)

---

### Task 4 · Sign Language Word Detection (`/sign.html`)
- **Notebook:** [`P1_Task4_Sign_Train.ipynb`](P1_Task4_Sign_Train.ipynb) | **Script:** [`P1_scripts/train_task4_sign.py`](P1_scripts/train_task4_sign.py)
- **Dataset:** 5 high-sample distinct words from `Angirekula/isl-isolated-40words`: **`friend`** (38 clips), **`hello`** (36 clips), **`okay`** (23 clips), **`thank_you`** (39 clips), **`water`** (18 clips) — **154 clips** (8 active mid-clip frames each = `1,232` frames), split **clip-disjoint** 80/20 (`123` train clips / `31` validation clips).
- **Step-by-Step Pipeline:**
  1. **Time-Window Enforcement (`sign_window_status()`):** Both frontend and `/sign/predict` enforce **`18:00 <= local_hour < 22:00` (6:00 PM – 10:00 PM)** by default. Outside this window, predictions are blocked and an offline schedule banner is shown. A highlighted **Evaluator Demo: Bypass 6 PM–10 PM Gate** toggle (`X-Bypass-Time: 1`) lets evaluators test outside those hours when needed.
  2. **Model (`sign_mobilenetv2.keras`):** MobileNetV2 (`128×128` RGB) trained with horizontal flip, zoom, translation, contrast augmentation, label smoothing (`0.05`), and top-35-layer fine-tuning.
  3. **GUI Modes:** Supports **Upload Image**, **Upload Video**, and **Real-Time Video (Webcam)** with 5-frame rolling mode smoothing.
- **Clip-Disjoint Evaluation:**
  - Clip-Level Accuracy: **`70.97%`** (5 classes; random baseline `20%`)
  - Single-Frame Accuracy: **`63.31%`**
- **Evaluation Visual:** ![Task 4 Confusion Matrices](P1_assets/task4_confusion_matrices.png)

---

### Task 5 · Car Colour & Traffic Signal Detection (`/traffic.html`)
- **Notebook:** [`P1_Task5_CarColor_Train.ipynb`](P1_Task5_CarColor_Train.ipynb) | **Script:** [`P1_scripts/train_task5_car.py`](P1_scripts/train_task5_car.py)
- **Models & Dataset:**
  - **Object Detection:** `yolov8n.onnx` (COCO `0=person`, `2=car`, `5=bus`, `7=truck`) with OpenCV NMS (`conf >= 0.25`, `iou = 0.45`).
  - **Car Colour Classifier (`car_color_model.joblib`):** `HistGradientBoostingClassifier` trained on **1,635** vehicle images from `duyan2803/vqa-cars-balanced-color` across 8 colour classes (`Black`, `Blue`, `Brown/Beige`, `Green`, `Grey/Silver`, `Red`, `White`, `Yellow/Orange`) using 44 HSV/Lab/RGB body-region features.
- **Rule & Visual Output:**
  - **Blue cars:** Drawn with a **Red rectangle** (`#ef4444`).
  - **Other colour cars:** Drawn with a **Blue rectangle** (`#3b82f6`).
  - **People:** Detected and counted as **People Present** (drawn with green dashed box).
  - **GUI:** Input image preview, annotated canvas, summary counters (`Total Cars`, `Blue Cars`, `Other Cars`, `People Present`), and per-car table.
- **Held-Out Test Evaluation (`327` vehicles):**
  - **Blue vs. Other Accuracy:** **`85.93%`**
  - **8-Class Car Colour Accuracy:** **`65.75%`**
- **Evaluation Visual:** ![Task 5 Confusion Matrices](P1_assets/task5_confusion_matrices.png)

---

### Task 6 · Nationality, Emotion, Age & Dress Colour Detection (`/nationality.html`)
- **Notebook:** [`P1_Task6_Nationality_Emotion_Train.ipynb`](P1_Task6_Nationality_Emotion_Train.ipynb) | **Script:** [`P1_scripts/train_task6_nat_emo.py`](P1_scripts/train_task6_nat_emo.py)
- **Models & Datasets:**
  1. **Nationality (`nationality_mobilenetv2.keras`):** MobileNetV2 (`96×96` RGB) trained on **12,000 balanced portraits** (`3,000` per class: `African`, `Indian`, `Other`, `United States`) from the course `UTKFace` dataset (`10,200` train / `1,800` val).
  2. **Facial Emotion (`emotion_fer_cnn.keras`):** 4-block BatchNorm CNN (`48×48` grayscale) trained on `abhilash88/fer2013-enhanced` (`25,117` train / `5,380` val / `5,390` test, 7 emotions).
  3. **Age:** Course baseline `epoch_005.keras` (`128×128` grayscale).
  4. **Dress Colour:** Samples upper-torso ROI below the detected face box and applies 2-cluster K-Means + HSV classification.
- **Conditional Output Rules:**

| Predicted Nationality | Displayed Outputs |
| :--- | :--- |
| **Indian** | Nationality + Emotion + Age + Dress Colour |
| **United States** | Nationality + Emotion + Age |
| **African** | Nationality + Emotion + Dress Colour |
| **Other** | Nationality + Emotion only |

- **Evaluation Metrics:**
  - Nationality (`UTKFace` balanced 4-class val, `1,800` images): **`66.33%`**
  - Emotion (`FER2013-enhanced` 7-class test, `5,390` images): **`56.42%`**
- **Evaluation Visual:** ![Task 6 Confusion Matrices](P1_assets/task6_confusion_matrices.png)

---

## 3. End-to-End Verification

[`test_all_tasks.py`](test_all_tasks.py) / [`P1_scripts/verify_v700.py`](P1_scripts/verify_v700.py) exercises the live `P1 Studio v7.0.0` HTTP server across all six tasks using the bundled real test samples in [`P1_test_samples/`](P1_test_samples):
- Verifies baseline `CPUModel` startup, `/tasks/status`, and all 6 HTML routes (`200 OK`).
- Verifies Task 1/2 `/frame` inference (`epoch_005.keras` / `CPUModel`) and confirms Task 2 automatic visitor counting (`#group` unchecked by default in `index.html`).
- Verifies Task 3 female voice rejection (`"Upload male voice."`), young male (`emotion: None`), and senior male `> 60` (`senior_citizen: True`, emotion returned).
- Verifies Task 4 sign word classification inside `18:00–22:00`, closed-window enforcement outside `18:00–22:00`, and the Evaluator Demo bypass (`X-Bypass-Time: 1` / `#bypassBtn`).
- Verifies Task 5 Blue-car → Red-box and Red-car → Blue-box rules plus person counting.
- Verifies Task 6 conditional output fields across `Indian`, `United States`, `African`, and `Other`.
