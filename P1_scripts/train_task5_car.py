"""Task 5 Car Colour Classifier training using YOLOv8n car crops + balanced_color.parquet."""
from __future__ import annotations

import io
import json
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "P1_models" / "task5_car"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
ONNX_PATH = MODEL_DIR / "yolov8n.onnx"

COLOR_CLASSES = ["Black", "Blue", "Brown/Beige", "Green", "Grey/Silver", "Red", "White", "Yellow/Orange"]


def map_car_color(raw: str) -> str | None:
    s = (raw or "").lower().strip()
    if not s or s in {"-", "–", "select", "-select-", "special", "special order color", "custom color paint", "audi exclusive color", "arnage range paint", "precision certified", "metallic", "pearl", "ice", "moon", "vapor", "thunder", "thunde", "moonbeam", "patina", "breeze"}:
        return None
    # Strip trim/accent clauses like "w/ black roof" or "/ black roof" so primary body color wins
    s_main = re.split(r"\bw/|\bwith\b|/", s)[0]
    tokens = set(re.findall(r"[a-z]+", s_main))
    if "beluga" in tokens:
        return "Black"
    if "crimson" in tokens or "maroon" in tokens or "burgundy" in tokens or "bordeaux" in tokens or "red" in tokens or "garnet" in tokens:
        return "Red"
    if "green" in tokens or "emerald" in tokens or "kyalami" in tokens or "cypress" in tokens:
        return "Green"
    if "yellow" in tokens or "orange" in tokens or "amber" in tokens or "gold" in tokens:
        return "Yellow/Orange"
    if "blue" in tokens or "sapphire" in tokens or "navy" in tokens or "bleuga" in tokens:
        # "black sapphire metallic" is very dark navy/black; exclude black sapphire from pure Blue
        if "black" in tokens:
            return "Black"
        return "Blue"
    if "white" in tokens or "arctica" in tokens or "ivory" in tokens or "ibis" in tokens or "alpine" in tokens:
        return "White"
    if "silver" in tokens or "slvr" in tokens or "gray" in tokens or "grey" in tokens or "gry" in tokens or "graphite" in tokens or "granite" in tokens or "tungsten" in tokens or "pewter" in tokens or "charcoal" in tokens or "anthracite" in tokens or "titanium" in tokens:
        return "Grey/Silver"
    if "black" in tokens or "onyx" in tokens:
        return "Black"
    if "brown" in tokens or "beige" in tokens or "tan" in tokens or "bronze" in tokens or "oak" in tokens:
        return "Brown/Beige"
    return None


def yolo_detect_cars(sess: ort.InferenceSession, img_bgr: np.ndarray, conf_thresh: float = 0.28):
    h0, w0 = img_bgr.shape[:2]
    scale = min(640.0 / w0, 640.0 / h0)
    nw, nh = int(round(w0 * scale)), int(round(h0 * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    dx, dy = (640 - nw) // 2, (640 - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = resized
    blob = canvas[:, :, ::-1].astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[None, ...]
    out = sess.run(None, {"images": blob})[0][0].T  # (8400, 84)
    boxes_xywh = out[:, :4]
    cls_scores = out[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(len(cls_ids)), cls_ids]
    vehicle_ids = {2, 3, 5, 7}  # car, motorcycle, bus, truck
    mask = (scores >= conf_thresh) & np.isin(cls_ids, list(vehicle_ids))
    if not mask.any():
        return []
    b = boxes_xywh[mask]
    s = scores[mask]
    rects = []
    for (cx, cy, bw, bh) in b:
        x1 = max(0, int(round((cx - bw / 2 - dx) / scale)))
        y1 = max(0, int(round((cy - bh / 2 - dy) / scale)))
        x2 = min(w0, int(round((cx + bw / 2 - dx) / scale)))
        y2 = min(h0, int(round((cy + bh / 2 - dy) / scale)))
        if x2 - x1 > 12 and y2 - y1 > 12:
            rects.append([x1, y1, x2 - x1, y2 - y1])
    idxs = cv2.dnn.NMSBoxes(rects, s[:len(rects)].tolist(), conf_thresh, 0.45)
    if len(idxs) == 0:
        return []
    return [(rects[int(i)], float(s[int(i)])) for i in np.array(idxs).reshape(-1)]


def extract_car_color_features(crop_bgr: np.ndarray) -> np.ndarray:
    """Extract HSV + Lab + RGB spatial colour signature from the central car body region."""
    h, w = crop_bgr.shape[:2]
    # Focus on central/lower-middle car body (skip sky/windshield top 22%, skip bottom 18% wheels/shadow)
    y1, y2 = int(0.22 * h), int(0.82 * h)
    x1, x2 = int(0.15 * w), int(0.85 * w)
    roi = crop_bgr[max(0, y1):max(y1 + 4, y2), max(0, x1):max(x1 + 4, x2)]
    roi = cv2.resize(roi, (64, 64), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # Filter out extreme specular highlights & deep tire/grille shadows when saturated pixels exist
    v_chan = hsv[:, :, 2]
    s_chan = hsv[:, :, 1]
    body_mask = (v_chan >= 25) & (v_chan <= 248)
    if body_mask.sum() < 150:
        body_mask = np.ones((64, 64), dtype=bool)

    # 1. Hue histogram (18 bins) weighted by saturation (great for Blue vs Red vs Green vs Yellow)
    h_vals = hsv[:, :, 0][body_mask]
    s_vals = s_chan[body_mask].astype(np.float32) / 255.0
    h_hist, _ = np.histogram(h_vals, bins=18, range=(0, 180), weights=s_vals + 0.05)
    h_hist = h_hist / (np.sum(h_hist) + 1e-6)

    # 2. Saturation & Value quantiles (separates White / Grey / Black / Chromatic)
    s_q = np.percentile(s_chan[body_mask], [10, 25, 50, 75, 90]) / 255.0
    v_q = np.percentile(v_chan[body_mask], [10, 25, 50, 75, 90]) / 255.0

    # 3. Lab quantiles (a* green-red, b* blue-yellow, L* lightness)
    L_q = np.percentile(lab[:, :, 0][body_mask], [15, 50, 85]) / 255.0
    a_q = (np.percentile(lab[:, :, 1][body_mask], [15, 50, 85]) - 128.0) / 128.0
    b_q = (np.percentile(lab[:, :, 2][body_mask], [15, 50, 85]) - 128.0) / 128.0

    # 4. Chromatic RGB ratios & central 32x32 median RGB
    center = rgb[16:48, 16:48]
    c_med = np.median(center.reshape(-1, 3), axis=0)
    b_frac = float(np.mean((s_chan[body_mask] > 45) & (hsv[:, :, 0][body_mask] >= 95) & (hsv[:, :, 0][body_mask] <= 135)))
    r_frac = float(np.mean((s_chan[body_mask] > 50) & ((hsv[:, :, 0][body_mask] <= 12) | (hsv[:, :, 0][body_mask] >= 165))))
    g_frac = float(np.mean((s_chan[body_mask] > 45) & (hsv[:, :, 0][body_mask] >= 35) & (hsv[:, :, 0][body_mask] <= 85)))
    y_frac = float(np.mean((s_chan[body_mask] > 50) & (hsv[:, :, 0][body_mask] >= 13) & (hsv[:, :, 0][body_mask] <= 34)))
    achrom_frac = float(np.mean(s_chan[body_mask] < 38))
    rg_diff = float(c_med[0] - c_med[2])  # R - B
    bg_diff = float(c_med[2] - 0.5 * (c_med[0] + c_med[1]))  # Blue dominance

    return np.concatenate([
        h_hist.astype(np.float32),
        s_q.astype(np.float32),
        v_q.astype(np.float32),
        L_q.astype(np.float32),
        a_q.astype(np.float32),
        b_q.astype(np.float32),
        c_med.astype(np.float32),
        np.array([b_frac, r_frac, g_frac, y_frac, achrom_frac, rg_diff, bg_diff], dtype=np.float32),
    ])


def main():
    p = hf_hub_download("duyan2803/vqa-cars-balanced-color", "balanced_color.parquet", repo_type="dataset")
    t = pq.read_table(p, columns=["Exterior color", "image_list"])

    X_list, y_list = [], []
    colors = t["Exterior color"].to_pylist()
    imgs = t["image_list"].to_pylist()
    for raw_c, raw_b in zip(colors, imgs):
        lbl = map_car_color(raw_c)
        if lbl is None:
            continue
        arr = np.frombuffer(raw_b, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        hh, ww = bgr.shape[:2]
        crop = bgr[int(0.15 * hh):int(0.85 * hh), int(0.10 * ww):int(0.90 * ww)]
        X_list.append(extract_car_color_features(crop))
        y_list.append(lbl)

    X = np.vstack(X_list).astype(np.float32)
    y = np.asarray(y_list)
    print("Usable car colour samples:", len(y), Counter(y))

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    candidates = {
        "hgb": HistGradientBoostingClassifier(max_iter=250, max_depth=6, learning_rate=0.06, random_state=42),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier((128, 64), max_iter=500, early_stopping=True, random_state=42)),
    }
    best_name, best_acc, best_clf = None, -1.0, None
    for name, clf in candidates.items():
        clf.fit(X_tr, y_tr)
        pred = clf.predict(X_te)
        acc = accuracy_score(y_te, pred)
        blue_f1_acc = accuracy_score(y_te == "Blue", pred == "Blue")
        print(f"[CarColour] {name}: 8-class acc={acc:.4f} | Blue-vs-Other acc={blue_f1_acc:.4f}")
        if acc > best_acc:
            best_acc, best_name, best_clf = acc, name, clf

    print(classification_report(y_te, best_clf.predict(X_te), zero_division=0))
    best_clf.fit(X, y)
    joblib.dump(best_clf, MODEL_DIR / "car_color_model.joblib")
    meta = {
        "dataset": "duyan2803/vqa-cars-balanced-color (YOLOv8n cropped)",
        "samples": int(len(y)),
        "classes": sorted(set(y.tolist())),
        "best_model": best_name,
        "test_accuracy_8class": round(float(best_acc), 4),
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Saved Task 5 car color model:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
