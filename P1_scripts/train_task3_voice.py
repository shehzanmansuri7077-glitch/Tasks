"""Train Task 3 Voice Models (Gender gate, Male Age + Senior >60, Male Emotion) on CREMA-D."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "P1_App" / "7.0.0"))
from voice_features import decode_wav_bytes, extract_features

DATA_DIR = ROOT / "P1_datasets" / "crema_d"
MODEL_DIR = ROOT / "P1_models" / "task3_voice"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

EMOTION_MAP = {
    "ANG": "Angry",
    "DIS": "Disgust",
    "FEA": "Fear",
    "HAP": "Happy",
    "NEU": "Neutral",
    "SAD": "Sad",
}


def load_demographics():
    demo = {}
    with open(DATA_DIR / "VideoDemographics.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            demo[row["ActorID"].strip()] = {
                "age": int(row["Age"]),
                "sex": row["Sex"].strip(),
            }
    return demo


def _proc_item(item):
    aid, emo_code, wav_bytes, sex_str, age_val = item
    try:
        samples, sr = decode_wav_bytes(wav_bytes)
        feat = extract_features(samples, sr)
        return feat, (1 if sex_str == "Male" else 0), age_val, EMOTION_MAP[emo_code], int(aid)
    except Exception:
        return None


def build_features():
    from concurrent.futures import ThreadPoolExecutor
    cache = DATA_DIR / "crema_features.npz"
    if cache.exists():
        print("Loading cached CREMA-D features:", cache)
        d = np.load(cache, allow_pickle=False)
        return d["X"], d["sex"], d["age"], d["emotion"], d["actor"]

    demo = load_demographics()
    X_list, sex_list, age_list, emo_list, act_list = [], [], [], [], []
    shards = [f"data/train-0000{i}-of-00004.parquet" for i in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for shard in shards:
            print("Downloading/reading", shard, flush=True)
            path = hf_hub_download("cfahlgren1/crema-d", shard, repo_type="dataset")
            table = pq.read_table(path, columns=["actor_id", "emotion_code", "audio"])
            actors = table["actor_id"].to_pylist()
            emos = table["emotion_code"].to_pylist()
            audios = table["audio"].to_pylist()
            items = []
            for aid, emo_code, aud in zip(actors, emos, audios):
                aid = str(aid).strip()
                emo_code = str(emo_code).strip()
                if aid in demo and emo_code in EMOTION_MAP:
                    items.append((aid, emo_code, aud["bytes"], demo[aid]["sex"], demo[aid]["age"]))
            for res in pool.map(_proc_item, items, chunksize=32):
                if res is not None:
                    f, s, a, e, act = res
                    X_list.append(f)
                    sex_list.append(s)
                    age_list.append(a)
                    emo_list.append(e)
                    act_list.append(act)
            print(f"  Total extracted so far: {len(X_list)}", flush=True)

    X = np.vstack(X_list).astype(np.float32)
    sex = np.asarray(sex_list, dtype=np.int32)
    age = np.asarray(age_list, dtype=np.float32)
    emotion = np.asarray(emo_list)
    actor = np.asarray(act_list, dtype=np.int32)
    np.savez_compressed(cache, X=X, sex=sex, age=age, emotion=emotion, actor=actor)
    print(f"Saved {len(X)} feature vectors to {cache}")
    return X, sex, age, emotion, actor


def main():
    X, sex, age, emotion, actor = build_features()
    print(f"Dataset shape: X={X.shape}, Male={int((sex==1).sum())}, Female={int((sex==0).sum())}")

    # 1. Gender Gate (Male=1 vs Female=0) - actor-disjoint split
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, te_idx = next(gss.split(X, sex, groups=actor))
    gender_candidates = {
        "rbf_svm": make_pipeline(StandardScaler(), SVC(C=4.0, probability=True, random_state=42)),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=400, early_stopping=True, random_state=42)),
        "hgb": HistGradientBoostingClassifier(max_iter=200, max_depth=6, random_state=42),
    }
    best_g_name, best_g_acc, best_g_model = None, -1.0, None
    for name, clf in gender_candidates.items():
        clf.fit(X[tr_idx], sex[tr_idx])
        acc = accuracy_score(sex[te_idx], clf.predict(X[te_idx]))
        print(f"[Gender] {name}: actor-disjoint test acc = {acc:.4f}")
        if acc > best_g_acc:
            best_g_acc, best_g_name, best_g_model = acc, name, clf
    # Refit best gender model on all data for production inference
    best_g_model.fit(X, sex)

    # 2. Male-only subset for Age, Senior (>60), and Emotion
    m_mask = sex == 1
    Xm, am, em, act_m = X[m_mask], age[m_mask], emotion[m_mask], actor[m_mask]
    senior_m = (am > 60).astype(np.int32)
    # Ensure both train & test contain senior male actors (>60)
    senior_actors = sorted(set(act_m[senior_m == 1]))
    young_actors = sorted(set(act_m[senior_m == 0]))
    rng = np.random.default_rng(42)
    te_seniors = set(rng.choice(senior_actors, size=2, replace=False))
    te_youngs = set(rng.choice(young_actors, size=8, replace=False))
    te_actors = te_seniors | te_youngs
    m_te = np.isin(act_m, list(te_actors))
    m_tr = ~m_te

    age_candidates = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=50.0)),
        "hgb_reg": HistGradientBoostingRegressor(max_iter=250, max_depth=5, learning_rate=0.05, random_state=42),
        "mlp_reg": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=500, early_stopping=True, random_state=42)),
    }
    best_a_name, best_a_mae, best_a_model = None, 1e9, None
    for name, reg in age_candidates.items():
        reg.fit(Xm[m_tr], am[m_tr])
        pred = reg.predict(Xm[m_te])
        mae = mean_absolute_error(am[m_te], pred)
        print(f"[Male Age] {name}: actor-disjoint test MAE = {mae:.2f} yrs")
        if mae < best_a_mae:
            best_a_mae, best_a_name, best_a_model = mae, name, reg

    # Senior (>60) dedicated classifier with balanced class weight (regularized linear generalizes best across unseen actors)
    senior_clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000, random_state=42),
    )
    senior_clf.fit(Xm[m_tr], senior_m[m_tr])
    s_pred = senior_clf.predict(Xm[m_te])
    s_acc = accuracy_score(senior_m[m_te], s_pred)
    print(f"[Male Senior >60] SVC balanced: actor-disjoint test acc = {s_acc:.4f}")
    print(classification_report(senior_m[m_te], s_pred, target_names=["<=60", ">60"], zero_division=0))

    # Refit male age & senior models on all male samples
    best_a_model.fit(Xm, am)
    senior_clf.fit(Xm, senior_m)

    # 3. Male Emotion classifier
    emo_candidates = {
        "rbf_svm": make_pipeline(StandardScaler(), SVC(C=4.0, probability=True, random_state=42)),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, early_stopping=True, random_state=42)),
        "rf": RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1),
    }
    best_e_name, best_e_acc, best_e_model = None, -1.0, None
    for name, clf in emo_candidates.items():
        clf.fit(Xm[m_tr], em[m_tr])
        acc = accuracy_score(em[m_te], clf.predict(Xm[m_te]))
        print(f"[Male Emotion] {name}: actor-disjoint test acc = {acc:.4f}")
        if acc > best_e_acc:
            best_e_acc, best_e_name, best_e_model = acc, name, clf
    best_e_model.fit(Xm, em)

    joblib.dump(best_g_model, MODEL_DIR / "gender_model.joblib")
    joblib.dump(best_a_model, MODEL_DIR / "age_model.joblib")
    joblib.dump(senior_clf, MODEL_DIR / "senior_model.joblib")
    joblib.dump(best_e_model, MODEL_DIR / "emotion_model.joblib")
    meta = {
        "dataset": "CREMA-D (cfahlgren1/crema-d + VideoDemographics.csv)",
        "samples_total": int(len(X)),
        "male_samples": int(m_mask.sum()),
        "female_samples": int((~m_mask).sum()),
        "male_senior_samples": int(senior_m.sum()),
        "gender_model": {"type": best_g_name, "actor_disjoint_acc": round(float(best_g_acc), 4)},
        "age_model": {"type": best_a_name, "actor_disjoint_mae_years": round(float(best_a_mae), 2)},
        "senior_model": {"type": "balanced_logreg", "actor_disjoint_acc": round(float(s_acc), 4)},
        "emotion_model": {"type": best_e_name, "actor_disjoint_acc": round(float(best_e_acc), 4),
                          "classes": list(best_e_model.classes_)},
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Saved Task 3 models:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
