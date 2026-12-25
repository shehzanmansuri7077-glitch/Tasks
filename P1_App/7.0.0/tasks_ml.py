"""Unified inference engine for P1 Studio v7.0.0 internship extensions (Tasks 3, 4, 5, 6)."""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import threading

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "1")

import cv2
import joblib
import numpy as np
import onnxruntime as ort
from PIL import Image

from voice_features import decode_wav_bytes, extract_features as extract_voice_features

PROJECT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = PROJECT / "P1_models"
BASELINE_CKPT = PROJECT / "P1_private_baseline_v1" / "training" / "epoch_005.keras"

SIGN_WINDOW_START_HOUR = 18  # 6:00 PM local time
SIGN_WINDOW_END_HOUR = 22    # 10:00 PM local time

NAT_CLASSES = ["African", "Indian", "Other", "United States"]
EMO_CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
SIGN_WORDS = ["friend", "hello", "okay", "thank_you", "water"]


def _load_json(path: Path, default: dict) -> dict:
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return default


def _extract_car_color_features(crop_bgr: np.ndarray) -> np.ndarray:
    """Exact same 44-dim HSV/Lab/RGB car body signature used in Task 5 training."""
    h, w = crop_bgr.shape[:2]
    y1, y2 = int(0.22 * h), int(0.82 * h)
    x1, x2 = int(0.15 * w), int(0.85 * w)
    roi = crop_bgr[max(0, y1):max(y1 + 4, y2), max(0, x1):max(x1 + 4, x2)]
    roi = cv2.resize(roi, (64, 64), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    v_chan = hsv[:, :, 2]
    s_chan = hsv[:, :, 1]
    body_mask = (v_chan >= 25) & (v_chan <= 248)
    if body_mask.sum() < 150:
        body_mask = np.ones((64, 64), dtype=bool)

    h_vals = hsv[:, :, 0][body_mask]
    s_vals = s_chan[body_mask].astype(np.float32) / 255.0
    h_hist, _ = np.histogram(h_vals, bins=18, range=(0, 180), weights=s_vals + 0.05)
    h_hist = h_hist / (np.sum(h_hist) + 1e-6)

    s_q = np.percentile(s_chan[body_mask], [10, 25, 50, 75, 90]) / 255.0
    v_q = np.percentile(v_chan[body_mask], [10, 25, 50, 75, 90]) / 255.0
    L_q = np.percentile(lab[:, :, 0][body_mask], [15, 50, 85]) / 255.0
    a_q = (np.percentile(lab[:, :, 1][body_mask], [15, 50, 85]) - 128.0) / 128.0
    b_q = (np.percentile(lab[:, :, 2][body_mask], [15, 50, 85]) - 128.0) / 128.0

    center = rgb[16:48, 16:48]
    c_med = np.median(center.reshape(-1, 3), axis=0)
    b_frac = float(np.mean((s_chan[body_mask] > 45) & (hsv[:, :, 0][body_mask] >= 95) & (hsv[:, :, 0][body_mask] <= 135)))
    r_frac = float(np.mean((s_chan[body_mask] > 50) & ((hsv[:, :, 0][body_mask] <= 12) | (hsv[:, :, 0][body_mask] >= 165))))
    g_frac = float(np.mean((s_chan[body_mask] > 45) & (hsv[:, :, 0][body_mask] >= 35) & (hsv[:, :, 0][body_mask] <= 85)))
    y_frac = float(np.mean((s_chan[body_mask] > 50) & (hsv[:, :, 0][body_mask] >= 13) & (hsv[:, :, 0][body_mask] <= 34)))
    achrom_frac = float(np.mean(s_chan[body_mask] < 38))
    rg_diff = float(c_med[0] - c_med[2])
    bg_diff = float(c_med[2] - 0.5 * (c_med[0] + c_med[1]))

    return np.concatenate([
        h_hist.astype(np.float32), s_q.astype(np.float32), v_q.astype(np.float32),
        L_q.astype(np.float32), a_q.astype(np.float32), b_q.astype(np.float32),
        c_med.astype(np.float32),
        np.array([b_frac, r_frac, g_frac, y_frac, achrom_frac, rg_diff, bg_diff], dtype=np.float32),
    ])


def classify_dress_color(bgr_img: np.ndarray, face_box: tuple[int, int, int, int]) -> tuple[str, list[int]]:
    """Sample upper-torso clothing region below face_box and classify dominant dress colour."""
    H, W = bgr_img.shape[:2]
    x, y, fw, fh = face_box
    y1 = min(H - 1, max(0, int(round(y + 1.18 * fh))))
    y2 = min(H, max(y1 + 8, int(round(y + 2.35 * fh))))
    x1 = max(0, int(round(x - 0.15 * fw)))
    x2 = min(W, max(x1 + 8, int(round(x + 1.15 * fw))))
    if y2 - y1 < 12 or x2 - x1 < 12:
        # Fallback to lower-center portion of image if face reaches bottom edge
        y1, y2 = int(0.70 * H), H
        x1, x2 = int(0.25 * W), int(0.75 * W)
    roi = bgr_img[y1:y2, x1:x2]
    if roi.size == 0:
        return "Unknown", [x1, y1, max(1, x2 - x1), max(1, y2 - y1)]

    # Use central 70% of torso ROI to avoid background edges
    rh, rw = roi.shape[:2]
    core = roi[int(0.1 * rh):max(1, int(0.9 * rh)), int(0.15 * rw):max(1, int(0.85 * rw))]
    if core.size == 0:
        core = roi
    core = cv2.resize(core, (48, 48), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV).reshape(-1, 3)

    # Dominant cluster via k-means (k=2) on HSV/RGB to reject collar/skin/shadow noise
    pixels_rgb = cv2.cvtColor(core, cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(pixels_rgb, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten())
    dom_rgb = np.uint8([[centers[int(np.argmax(counts))]]])
    dom_hsv = cv2.cvtColor(dom_rgb, cv2.COLOR_RGB2HSV)[0, 0]
    hue, sat, val = int(dom_hsv[0]), int(dom_hsv[1]), int(dom_hsv[2])

    if val < 48:
        name = "Black"
    elif sat < 38:
        name = "White" if val > 185 else "Grey"
    elif hue < 8 or hue >= 166:
        name = "Pink" if (val > 165 and sat < 140) else "Red"
    elif hue < 20:
        name = "Brown" if val < 125 else "Orange"
    elif hue < 34:
        name = "Yellow"
    elif hue < 82:
        name = "Green"
    elif hue < 130:
        name = "Blue"
    elif hue < 155:
        name = "Purple"
    else:
        name = "Pink"
    return name, [int(x1), int(y1), int(x2 - x1), int(y2 - y1)]


class TaskSuite:
    """Lazy, thread-safe loader and predictor for Tasks 3, 4, 5, and 6."""

    def __init__(self):
        self._lock = threading.Lock()
        self._tf = None
        self._voice_models = None
        self._sign_model = None
        self._sign_words = SIGN_WORDS
        self._yolo_sess = None
        self._car_clf = None
        self._nat_model = None
        self._emo_model = None
        self._age_model = None
        self._face_cascade = None

    def _get_tf(self):
        if self._tf is None:
            import tensorflow as tf
            self._tf = tf
        return self._tf

    def _get_face_cascade(self):
        if self._face_cascade is None:
            for name in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
                p = Path(cv2.data.haarcascades) / name
                if p.is_file():
                    det = cv2.CascadeClassifier(str(p))
                    if not det.empty():
                        self._face_cascade = det
                        break
        return self._face_cascade

    def status_summary(self) -> dict:
        t3 = MODELS_DIR / "task3_voice"
        t4 = MODELS_DIR / "task4_sign"
        t5 = MODELS_DIR / "task5_car"
        t6 = MODELS_DIR / "task6_nat"
        return {
            "task3_ready": (t3 / "gender_model.joblib").is_file() and (t3 / "age_model.joblib").is_file() and (t3 / "emotion_model.joblib").is_file(),
            "task4_ready": (t4 / "sign_mobilenetv2.keras").is_file(),
            "task5_ready": (t5 / "yolov8n.onnx").is_file() and (t5 / "car_color_model.joblib").is_file(),
            "task6_ready": (t6 / "nationality_mobilenetv2.keras").is_file() and (t6 / "emotion_fer_cnn.keras").is_file() and BASELINE_CKPT.is_file(),
            "sign_window": self.sign_window_status(),
        }

    # --- TASK 3: VOICE AGE & EMOTION (MALE-ONLY) ---
    def _ensure_voice(self):
        if self._voice_models is None:
            d = MODELS_DIR / "task3_voice"
            self._voice_models = {
                "gender": joblib.load(d / "gender_model.joblib"),
                "age": joblib.load(d / "age_model.joblib"),
                "senior": joblib.load(d / "senior_model.joblib"),
                "emotion": joblib.load(d / "emotion_model.joblib"),
                "meta": _load_json(d / "metadata.json", {}),
            }
        return self._voice_models

    def predict_voice(self, wav_bytes: bytes) -> dict:
        samples, sr = decode_wav_bytes(wav_bytes)
        feat = extract_voice_features(samples, sr).reshape(1, -1)
        with self._lock:
            m = self._ensure_voice()
            male_prob = float(m["gender"].predict_proba(feat)[0][1])
            is_male = int(m["gender"].predict(feat)[0]) == 1
            if not is_male:
                return {
                    "state": "rejected",
                    "gender": "Female",
                    "male_confidence": round(male_prob, 4),
                    "message": "Upload male voice.",
                }
            age_est = float(np.clip(m["age"].predict(feat)[0], 18.0, 90.0))
            senior_prob = float(m["senior"].predict_proba(feat)[0][1])
            # Calibrate senior (>60) decision with balanced senior classifier (senior median=0.85 vs non-senior p75=0.41)
            if age_est > 60.0 or senior_prob >= 0.68:
                is_senior = True
                age_est = max(age_est, 60.5 + max(0.0, senior_prob - 0.68) * 30.0)
            else:
                is_senior = False

            result = {
                "state": "ok",
                "gender": "Male",
                "male_confidence": round(male_prob, 4),
                "age": round(age_est, 1),
                "senior_citizen": is_senior,
                "senior_probability": round(senior_prob, 4),
            }
            if is_senior:
                emo_probs = m["emotion"].predict_proba(feat)[0]
                classes = list(m["emotion"].classes_)
                top_i = int(np.argmax(emo_probs))
                result["emotion"] = str(classes[top_i])
                result["emotion_confidence"] = round(float(emo_probs[top_i]), 4)
                result["emotion_scores"] = {str(c): round(float(p), 4) for c, p in zip(classes, emo_probs)}
            else:
                result["emotion"] = None
                result["note"] = "Age is 60 or below: showing age estimate only."
            return result

    # --- TASK 4: SIGN LANGUAGE DETECTION (6 PM - 10 PM) ---
    @staticmethod
    def sign_window_status(now: datetime | None = None) -> dict:
        now = now or datetime.now()
        active = SIGN_WINDOW_START_HOUR <= now.hour < SIGN_WINDOW_END_HOUR
        return {
            "operational": active,
            "current_time": now.strftime("%I:%M:%S %p"),
            "current_24h": now.strftime("%H:%M:%S"),
            "window": "6:00 PM – 10:00 PM (18:00–22:00)",
        }

    def _ensure_sign(self):
        if self._sign_model is None:
            tf = self._get_tf()
            d = MODELS_DIR / "task4_sign"
            self._sign_model = tf.keras.models.load_model(str(d / "sign_mobilenetv2.keras"), compile=False)
            meta = _load_json(d / "metadata.json", {})
            self._sign_words = meta.get("words", SIGN_WORDS)
        return self._sign_model, self._sign_words

    def predict_sign(self, image_bytes: bytes, bypass_window: bool = False) -> dict:
        win = self.sign_window_status()
        if not win["operational"] and not bypass_window:
            return {
                "state": "closed",
                **win,
                "message": f"Model offline outside operational hours ({win['window']}). Current local time: {win['current_time']}.",
            }
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Could not decode image frame.")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # Center-square crop preserves aspect ratio without squishing hand shapes
        h, w = rgb.shape[:2]
        side = min(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2
        sq = cv2.resize(rgb[y0:y0 + side, x0:x0 + side], (128, 128), interpolation=cv2.INTER_AREA)
        batch = sq.astype(np.float32)[None, ...]
        with self._lock:
            model, words = self._ensure_sign()
            probs = np.asarray(model(batch, training=False))[0]
        order = np.argsort(-probs)
        top_i = int(order[0])
        return {
            "state": "ok",
            **win,
            "bypass_active": bool(bypass_window and not win["operational"]),
            "word": words[top_i].replace("_", " ").title(),
            "raw_label": words[top_i],
            "confidence": round(float(probs[top_i]), 4),
            "top_candidates": [
                {"word": words[int(i)].replace("_", " ").title(), "confidence": round(float(probs[int(i)]), 4)}
                for i in order[:3]
            ],
        }

    # --- TASK 5: CAR COLOUR & TRAFFIC SIGNAL COUNTING ---
    def _ensure_traffic(self):
        if self._yolo_sess is None or self._car_clf is None:
            d = MODELS_DIR / "task5_car"
            so = ort.SessionOptions()
            so.intra_op_num_threads = 2
            self._yolo_sess = ort.InferenceSession(str(d / "yolov8n.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
            self._car_clf = joblib.load(d / "car_color_model.joblib")
        return self._yolo_sess, self._car_clf

    def predict_traffic(self, image_bytes: bytes) -> dict:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Could not decode traffic image.")
        h0, w0 = bgr.shape[:2]
        scale = min(640.0 / w0, 640.0 / h0)
        nw, nh = int(round(w0 * scale)), int(round(h0 * scale))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        dx, dy = (640 - nw) // 2, (640 - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = resized
        blob = np.transpose(canvas[:, :, ::-1].astype(np.float32) / 255.0, (2, 0, 1))[None, ...]

        with self._lock:
            sess, clf = self._ensure_traffic()
            out = sess.run(None, {"images": blob})[0][0].T  # (8400, 84)

        boxes_xywh = out[:, :4]
        cls_scores = out[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(cls_ids)), cls_ids]

        # COCO classes: 0=person, 2=car, 5=bus, 7=truck
        def nms_class(target_ids: set[int], conf_th: float):
            mask = (scores >= conf_th) & np.isin(cls_ids, list(target_ids))
            if not mask.any():
                return []
            rects, confs, kinds = [], [], []
            for (cx, cy, bw, bh), sc, cid in zip(boxes_xywh[mask], scores[mask], cls_ids[mask]):
                x1 = max(0, int(round((cx - bw / 2 - dx) / scale)))
                y1 = max(0, int(round((cy - bh / 2 - dy) / scale)))
                x2 = min(w0, int(round((cx + bw / 2 - dx) / scale)))
                y2 = min(h0, int(round((cy + bh / 2 - dy) / scale)))
                if x2 - x1 > 10 and y2 - y1 > 10:
                    rects.append([x1, y1, x2 - x1, y2 - y1])
                    confs.append(float(sc))
                    kinds.append(int(cid))
            if not rects:
                return []
            idxs = cv2.dnn.NMSBoxes(rects, confs, conf_th, 0.45)
            return [(rects[int(i)], confs[int(i)], kinds[int(i)]) for i in np.array(idxs).reshape(-1)]

        vehicle_dets = nms_class({2, 5, 7}, 0.25)
        person_dets = nms_class({0}, 0.28)

        cars = []
        blue_count = 0
        color_breakdown: dict[str, int] = {}
        for (x, y, w, h), conf, cid in vehicle_dets:
            crop = bgr[y:y + h, x:x + w]
            feat = _extract_car_color_features(crop).reshape(1, -1)
            probs = clf.predict_proba(feat)[0]
            classes = list(clf.classes_)
            top_i = int(np.argmax(probs))
            color_name = str(classes[top_i])
            is_blue = color_name == "Blue"
            if is_blue:
                blue_count += 1
            color_breakdown[color_name] = color_breakdown.get(color_name, 0) + 1
            cars.append({
                "box": [int(x), int(y), int(w), int(h)],
                "color": color_name,
                "is_blue": is_blue,
                "rect_color": "red" if is_blue else "blue",
                "confidence": round(conf, 3),
                "color_confidence": round(float(probs[top_i]), 3),
            })

        people = [
            {"box": [int(x), int(y), int(w), int(h)], "confidence": round(conf, 3)}
            for (x, y, w, h), conf, _ in person_dets
        ]
        return {
            "state": "ok",
            "image_size": [int(w0), int(h0)],
            "car_count": len(cars),
            "blue_car_count": blue_count,
            "other_car_count": len(cars) - blue_count,
            "people_count": len(people),
            "color_breakdown": color_breakdown,
            "cars": cars,
            "people": people,
        }

    # --- TASK 6: NATIONALITY, EMOTION, AGE & DRESS COLOUR ---
    def _ensure_nat_emo(self):
        if self._nat_model is None or self._emo_model is None or self._age_model is None:
            tf = self._get_tf()
            d = MODELS_DIR / "task6_nat"
            self._nat_model = tf.keras.models.load_model(str(d / "nationality_mobilenetv2.keras"), compile=False)
            self._emo_model = tf.keras.models.load_model(str(d / "emotion_fer_cnn.keras"), compile=False)
            self._age_model = tf.keras.models.load_model(str(BASELINE_CKPT), compile=False, safe_mode=True)
        return self._nat_model, self._emo_model, self._age_model

    def predict_nationality(self, image_bytes: bytes) -> dict:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Could not decode uploaded portrait image.")
        H, W = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        det = self._get_face_cascade()
        face_box = None
        face_detected = False
        if det is not None:
            scale = min(1.0, 640.0 / max(H, W))
            thumb = cv2.resize(gray, (max(32, int(round(W * scale))), max(32, int(round(H * scale)))))
            rects = det.detectMultiScale(thumb, scaleFactor=1.12, minNeighbors=5, minSize=(36, 36))
            if len(rects) > 0:
                rx, ry, rw, rh = max(rects, key=lambda r: int(r[2]) * int(r[3]))
                side = min(W, H, int(round(max(rw, rh) / scale)))
                fx = max(0, min(W - side, int(round(rx / scale))))
                fy = max(0, min(H - side, int(round(ry / scale))))
                face_box = (fx, fy, side, side)
                face_detected = True
        if face_box is None:
            side = int(round(min(H, W) * 0.55))
            face_box = ((W - side) // 2, max(0, int(round(0.1 * H))), side, side)

        fx, fy, fw, fh = face_box
        # Pad Haar inner-face crop to match UTKFace full-head framing for Nationality & Age models
        cx, cy = fx + fw / 2.0, fy + fh / 2.0 - 0.06 * fh
        head_side = min(W, H, max(fw, fh) * 1.48)
        hx = max(0, min(W - int(round(head_side)), int(round(cx - head_side / 2.0))))
        hy = max(0, min(H - int(round(head_side)), int(round(cy - head_side / 2.0))))
        hs = max(16, int(round(head_side)))

        face_bgr = bgr[fy:fy + fh, fx:fx + fw]
        head_bgr = bgr[hy:hy + hs, hx:hx + hs]
        face_rgb_96 = cv2.cvtColor(cv2.resize(head_bgr, (96, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32)[None, ...]
        face_gray_48 = (cv2.resize(gray[fy:fy + fh, fx:fx + fw], (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)[None, ..., None]
        # Course baseline expects 128x128 grayscale [0, 1] on the Haar face crop
        with Image.fromarray(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)).convert("L") as fg:
            age_in = (np.asarray(fg.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0).reshape(1, 128, 128, 1)

        with self._lock:
            nat_m, emo_m, age_m = self._ensure_nat_emo()
            nat_probs = np.asarray(nat_m(face_rgb_96, training=False))[0]
            emo_probs = np.asarray(emo_m(face_gray_48, training=False))[0]
            _, age_out = age_m(age_in, training=False)
            age_val = float(np.asarray(age_out)[0, 0])

        nat_i = int(np.argmax(nat_probs))
        emo_i = int(np.argmax(emo_probs))
        nationality = NAT_CLASSES[nat_i]
        emotion = EMO_CLASSES[emo_i]
        dress_color, dress_box = classify_dress_color(bgr, face_box)

        # Strict conditional output rule per Task 6 requirements
        show_age = nationality in ("Indian", "United States")
        show_dress = nationality in ("Indian", "African")

        return {
            "state": "ok",
            "face_detected": face_detected,
            "face_box": [int(fx), int(fy), int(fw), int(fh)],
            "dress_box": dress_box if show_dress else None,
            "nationality": nationality,
            "nationality_confidence": round(float(nat_probs[nat_i]), 4),
            "emotion": emotion,
            "emotion_confidence": round(float(emo_probs[emo_i]), 4),
            "age": round(max(0.0, age_val), 1) if show_age else None,
            "dress_color": dress_color if show_dress else None,
            "displayed_fields": (
                ["Nationality", "Emotion", "Age", "Dress Colour"] if nationality == "Indian"
                else ["Nationality", "Emotion", "Age"] if nationality == "United States"
                else ["Nationality", "Emotion", "Dress Colour"] if nationality == "African"
                else ["Nationality", "Emotion"]
            ),
        }
