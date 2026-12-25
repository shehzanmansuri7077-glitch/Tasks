# P1 Studio v7.0.0 — Age, Gender & Multimodal Internship Extensions

Built directly on the **P1 UTKFace Course Baseline** (`P1_private_baseline_v1/training/epoch_005.keras`, 128×128 grayscale dual-head CNN with 5,107,458 parameters predicting `age_out` and `gender_out`), **P1 Studio v7.0.0** unifies the original course portrait/visit tasks with all four additional internship ML tasks in one local web GUI and reproducible training suite.

### Quick Evaluator Links

| Item | Location | Purpose |
| :--- | :--- | :--- |
| **Launch 6-Task GUI** | [`Start P1 v7.0.0.cmd`](Start%20P1%20v7.0.0.cmd) / [`P1_App/7.0.0/studio.py`](P1_App/7.0.0/studio.py) | Opens unified local web studio across all 6 tasks |
| **End-to-End Test Script** | [`test_all_tasks.py`](test_all_tasks.py) / [`P1_scripts/verify_v700.py`](P1_scripts/verify_v700.py) | Verifies all 6 tasks offline via bundled [`P1_test_samples/`](P1_test_samples) |
| **Full Technical Report** | [`REPORT.md`](REPORT.md) | Architecture, logic rules, metrics & confusion matrices |
| **Course Baseline Notebook** | [`P1_Train_LowRAM.ipynb`](P1_Train_LowRAM.ipynb) | Original UTKFace age & gender baseline training |
| **Extension Notebooks** | [`Task 3`](P1_Task3_Voice_Train.ipynb) · [`Task 4`](P1_Task4_Sign_Train.ipynb) · [`Task 5`](P1_Task5_CarColor_Train.ipynb) · [`Task 6`](P1_Task6_Nationality_Emotion_Train.ipynb) | Executed notebooks with outputs & confusion matrices |
| **Evaluation Plots** | [`P1_assets/`](P1_assets) | Saved confusion matrices for Tasks 3–6 |

---

## Quick Start (Windows / Cross-Platform)

1. Install dependencies (already installed if using the local `.venv`):
   ```powershell
   pip install -r requirements.txt
   ```
2. Run the automated verification suite across all 6 tasks immediately after cloning (uses real compact samples bundled in `P1_test_samples/`):
   ```powershell
   python test_all_tasks.py
   ```
3. Launch the interactive 6-task web application:
   - **Windows:** Double-click **`Start P1 v7.0.0.cmd`**
   - **Any OS / Terminal:** `python -I -B -u P1_App/7.0.0/studio.py`
4. Keep the console window open; the app serves `http://127.0.0.1:<port>/` with tabs for all 6 tasks.

---

## Implemented Tasks & Models

| Task | Feature | Models & Datasets | Measured Metrics | Key Rules & GUI |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline** | Age & Gender CNN | `epoch_005.keras` trained on `UTKFace` (`23,708` images) | Gender `85.19%` · Age MAE `7.69` yrs | Dual-head 128×128 grayscale CNN (`age_out`, `gender_out`) |
| **Task 1** | Long Hair Identification (`/portrait.html`) | `epoch_005.keras` + hair length continuity analysis | Uses baseline CNN (`85.19%` gender / `7.69` yrs MAE) | Ages `20–30`: Long hair → Female, Short hair → Male; `<20` or `>30`: keeps baseline model label |
| **Task 2** | Senior Citizen Visits (`/index.html`) | `epoch_005.keras` + OpenCV Haar face detector + multi-visitor tracker | Uses baseline CNN (`85.19%` gender / `7.69` yrs MAE) | Multi-person webcam/video; counts visitors automatically (no popup interruption by default); marks `age > 60` as Senior Citizen; exports verified CSV to `P1_private_visits/` |
| **Task 3** | Voice Age & Emotion (`/voice.html`) | 76-dim FFT/F0/MFCC/spectral features on `CREMA-D` (`7,441` clips): `gender_model.joblib`, `age_model.joblib`, `senior_model.joblib`, `emotion_model.joblib` | Gender `91.82%` · Senior `77.00%` CV · Age MAE `12.17` yrs · Emotion `53.41%` | Rejects female voices with **`"Upload male voice."`**; male `>60` → Senior Citizen + Emotion; male `<=60` → Age only; supports file upload & mic recording |
| **Task 4** | Sign Language Detection (`/sign.html`) | `sign_mobilenetv2.keras` (MobileNetV2 fine-tuned on 5 words from `Angirekula/isl-isolated-40words`: *Friend, Hello, Okay, Thank You, Water*) | Clip-level `70.97%` · Frame-level `63.31%` | Operational strictly during **6:00 PM – 10:00 PM (`18:00–22:00`)** local time by default, with a highlighted **Evaluator Demo Bypass** toggle for out-of-hours review; supports **Upload Image**, **Upload Video**, and **Webcam** |
| **Task 5** | Car Colour & Traffic Signal (`/traffic.html`) | `yolov8n.onnx` (COCO vehicle & person detection) + `car_color_model.joblib` (`duyan2803/vqa-cars-balanced-color`, `1,635` cars) | Blue-vs-Other `85.93%` · 8-Class Colour `65.75%` | Draws **Red rectangle** for Blue cars, **Blue rectangles** for other colour cars, counts total cars and people present with input image preview |
| **Task 6** | Nationality & Emotion (`/nationality.html`) | `nationality_mobilenetv2.keras` (`UTKFace`, `12,000` balanced) + `emotion_fer_cnn.keras` (`abhilash88/fer2013-enhanced`, `35,887` total) + `epoch_005.keras` + HSV/K-Means dress colour | Nationality `66.33%` (4-class) · Emotion `56.42%` (7-class) | **Indian** → Nationality, Emotion, Age, Dress Colour; **United States** → Nationality, Emotion, Age; **African** → Nationality, Emotion, Dress Colour; **Other** → Nationality, Emotion only |

---

## Repository Structure

```text
C:\P1\
├── Start P1 v7.0.0.cmd                         # Windows launcher for unified 6-task studio
├── test_all_tasks.py                           # Root end-to-end test runner (Tasks 1–6)
├── README.md                                   # Project overview & quick start
├── REPORT.md                                   # Detailed step-by-step technical report
├── SUBMISSION_GUIDE.md                         # Final submission checklist & report text
├── requirements.txt                            # Pinned Python dependencies
├── .gitignore                                  # Excludes raw datasets, venv, private CSVs & legacy builds
├── P1_test_samples\                            # Compact real test samples (~279 KB) for offline tests
├── P1_App\7.0.0\                               # Unified local web application (Tasks 1–6)
│   ├── studio.py                               # Local HTTP server & Task 1/2 CPU inference worker
│   ├── tasks_ml.py                             # Inference engine for Tasks 3, 4, 5, and 6
│   ├── voice_features.py                       # Shared 76-dim acoustic feature extractor
│   ├── portrait.html                           # Task 1 GUI
│   ├── index.html                              # Task 2 GUI
│   ├── voice.html                              # Task 3 GUI
│   ├── sign.html                               # Task 4 GUI
│   ├── traffic.html                            # Task 5 GUI
│   └── nationality.html                        # Task 6 GUI
├── P1_models\                                  # Trained model weights & metadata
│   ├── task3_voice\
│   ├── task4_sign\
│   ├── task5_car\
│   └── task6_nat\
├── P1_assets\                                  # Confusion matrices & evaluation plots
├── P1_scripts\                                 # Training & verification scripts
├── P1_private_baseline_v1\                     # Course baseline checkpoint & split metadata
├── P1_Train_LowRAM.ipynb                       # Course baseline training notebook
├── P1_Task3_Voice_Train.ipynb                  # Executed Task 3 notebook (with plots & checks)
├── P1_Task4_Sign_Train.ipynb                   # Executed Task 4 notebook (with plots & checks)
├── P1_Task5_CarColor_Train.ipynb               # Executed Task 5 notebook (with plots & checks)
└── P1_Task6_Nationality_Emotion_Train.ipynb    # Executed Task 6 notebook (with plots & checks)
```

---

## Reproducing Training & Verification

```powershell
# Run end-to-end verification of all 6 tasks against the live local server (offline-ready)
python test_all_tasks.py
# Or directly:
python P1_scripts/verify_v700.py

# Re-train individual task models (optional; pre-trained models are included in P1_models\)
python P1_scripts/train_task3_voice.py
python P1_scripts/train_task4_sign.py
python P1_scripts/train_task5_car.py
python P1_scripts/train_task6_nat_emo.py
```

---

## Provenance & Credits

- **Course Baseline:** Adapted from `aslin72`'s `AGE_GENDER_DETECTION` UTKFace architecture (`P1_Train_LowRAM.ipynb`).
- **Datasets Used for Internship Extensions:** `UTKFace` (age, gender, nationality), `CREMA-D` (`cfahlgren1/crema-d` + `CheyneyComputerScience/CREMA-D/VideoDemographics.csv`), `Angirekula/isl-isolated-40words`, `duyan2803/vqa-cars-balanced-color`, and `abhilash88/fer2013-enhanced`, plus COCO-pretrained `yolov8n.onnx`.
