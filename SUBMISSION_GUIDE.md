# Final Internship Submission Checklist (`P1 Studio v7.0.0`)

Use this checklist to complete the **one-time submission** form accurately:

## 1. GitHub Repository (`C:\P1`)
1. Open **GitHub Desktop** → **File** → **Add Local Repository** → select `C:\P1`.
2. Verify the repository shows a clean commit (already committed locally on branch `main`).
3. Click **Publish repository**:
   - Name: `P1` (or your preferred public repo name)
   - Uncheck **"Keep this code private"** so evaluators can access it without login!
4. Verify in an incognito browser window that your repo opens cleanly and shows `README.md`, `REPORT.md`, `test_all_tasks.py`, `P1_App/7.0.0/`, `P1_models/`, `P1_scripts/`, `P1_assets/`, and all notebooks.
5. Paste the public GitHub URL (e.g. `https://github.com/<your-username>/P1`) into the **GitHub Repository** field.

## 2. Google Drive Datasets (`C:\P1\P1_Drive_Datasets`)
1. Upload the folder `C:\P1\P1_Drive_Datasets` (or its 5 task dataset folders + `README_DATASETS.txt`, ~1.02 GB total) to your **Google Drive**.
2. Right-click the folder → **Share** → **General access: Anyone with the link (Viewer)**.
3. Copy the folder link and paste it into the **Google Drive (Datasets)** field.

## 3. WhatsApp Number
- Enter your active WhatsApp number with country code (e.g. `+91 98765 43210`).

---

## 4. Copy-Paste Text for "Project report" Field

```text
PROJECT TITLE: P1 Studio v7.0.0 — Real-Time Age, Gender & Multimodal Internship Suite
BASE PROJECT CONTINUITY: Built directly on top of the UTKFace course training project (P1_Train_LowRAM.ipynb & P1_private_baseline_v1/training/epoch_005.keras: 5,107,458-parameter dual-head 128x128 grayscale CNN achieving 85.19% gender accuracy and 7.69 years age MAE on 2,215 validation images). All 6 internship tasks are integrated into one unified local web application (Start P1 v7.0.0.cmd -> P1_App/7.0.0/studio.py) with an offline-capable automated test suite (test_all_tasks.py / P1_scripts/verify_v700.py), reproducible training scripts, and executed notebooks with confusion matrices (P1_assets/).

IMPLEMENTED TASKS & MEASURED RESULTS:

1. Task 1 — Long Hair Identification (/portrait.html):
- Uses baseline epoch_005.keras face age/gender CNN + OpenCV Haar face detection (with manual box fallback) + crown-to-shoulder color-continuity hair length analysis.
- Logic rule: For individuals aged 20 to 30, Long hair overrides output to Female and Short hair overrides output to Male (even if biological prediction differs). Outside 20-30 (<20 or >30), the baseline model gender prediction is preserved regardless of hair length.
- GUI supports image upload, webcam, and video playback.

2. Task 2 — Senior Citizen Identification (/index.html):
- Multi-person webcam and uploaded video detection (up to 8 largest faces per frame) using epoch_005.keras / CPUModel.
- Automatically tracks returning visitors without interrupting video playback, marks age > 60 as Senior Citizen, tracks Over-60 counts, and exports Excel-compatible UTF-8-BOM CSV logs (visit_id, age, gender, senior_over_60, visit_time) to P1_private_visits/.

3. Task 3 — Age & Emotion Detection Through Voice (/voice.html | P1_Task3_Voice_Train.ipynb):
- Trained on CREMA-D (7,441 WAV clips across 91 actors) using 76 acoustic features (FFT F0/pitch stats, jitter, shimmer, spectral features, 40 MFCCs, 13 delta-MFCCs; voice_features.py).
- Actor-disjoint evaluation: Gender Gate RBF-SVM = 91.82% accuracy; Male Senior (>60) 5-fold CV = 77.00% accuracy; Male Age Ridge 5-fold CV = 12.17 years MAE; Male 6-Class Emotion RBF-SVM = 53.41% accuracy.
- Logic rule: Rejects female voices immediately with exact message "Upload male voice."; male > 60 marks Senior Citizen and predicts emotion; male <= 60 outputs age only. GUI supports audio file upload and live mic recording.

4. Task 4 — Sign Language Word Detection (/sign.html | P1_Task4_Sign_Train.ipynb):
- MobileNetV2 (128x128 RGB) trained on 5 isolated ISL words from Angirekula/isl-isolated-40words (Friend, Hello, Okay, Thank You, Water; 154 clips, clip-disjoint split).
- Evaluation: 70.97% clip-level accuracy (63.31% frame-level across 5 classes).
- Enforces operational window 6:00 PM - 10:00 PM (18:00-22:00) local time by default in both frontend and /sign/predict, plus a highlighted Evaluator Demo bypass toggle for out-of-hours review. GUI supports Image Upload, Video Upload, and Live Webcam.

5. Task 5 — Car Colour & Traffic Signal Detection (/traffic.html | P1_Task5_CarColor_Train.ipynb):
- YOLOv8n ONNX detector (vehicles + pedestrians) paired with HistGradientBoostingClassifier trained on 1,635 vehicles from vqa-cars-balanced-color (44 HSV/Lab/RGB features, 8 colours).
- Evaluation (327 held-out test vehicles): 85.93% Blue-vs-Other accuracy; 65.75% 8-class colour accuracy.
- Visual rule: Draws Red rectangles around Blue cars, Blue rectangles around other colour cars, counts total cars and People Present, with side-by-side input preview and annotated output.

6. Task 6 — Nationality, Emotion, Age & Dress Colour Detection (/nationality.html | P1_Task6_Nationality_Emotion_Train.ipynb):
- Nationality MobileNetV2 (12,000 balanced UTKFace portraits: 66.33% 4-class val accuracy) + FER2013-enhanced 4-block CNN (35,887 images: 56.42% 7-class test accuracy) + baseline epoch_005.keras age + K-Means/HSV upper-torso dress colour.
- Conditional logic: Indian -> Nationality, Emotion, Age, Dress Colour; United States -> Nationality, Emotion, Age; African -> Nationality, Emotion, Dress Colour; Other -> Nationality, Emotion only. GUI shows input preview alongside conditional results.

VERIFICATION:
All 6 tasks pass end-to-end automated testing (`python test_all_tasks.py`) against the live local server. Complete documentation, confusion matrices, pre-trained models, and test samples are included in the repository, and all training datasets are shared in the linked Google Drive archive.
```
