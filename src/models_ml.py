from pathlib import Path
from typing import Dict, Tuple

import json
import joblib
import numpy as np
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .data_preprocessing import get_class_names, TRAIN_DIR, VALID_DIR, IMG_HEIGHT, IMG_WIDTH
from .models_cnn import get_feature_extractor


DATA_FEATURES_DIR = Path("data") / "features"
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")

DATA_FEATURES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _load_image(path: str) -> np.ndarray:
    img_raw = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img_raw, channels=3)
    img = tf.image.resize(img, [IMG_HEIGHT, IMG_WIDTH])
    img = img / 255.0
    return img.numpy()


def extract_features() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Use the trained CNN as a feature extractor on all train/valid images.
    We will create a combined dataset and then split into train/val/test for ML models.
    """
    feature_extractor = get_feature_extractor()

    class_names = get_class_names(TRAIN_DIR)
    class_to_idx: Dict[str, int] = {c: i for i, c in enumerate(class_names)}

    image_paths = []
    labels = []

    # Collect from train and valid directories
    for base_dir in [TRAIN_DIR, VALID_DIR]:
        for class_dir in base_dir.iterdir():
            if not class_dir.is_dir():
                continue
            label_idx = class_to_idx[class_dir.name]
            for ext in ("*.JPG", "*.jpg"):
                for img_path in class_dir.glob(ext):
                    image_paths.append(str(img_path))
                    labels.append(label_idx)

    labels_array = np.array(labels)

    # Process in batches for efficiency
    batch_size = 64
    features_list = []

    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i : i + batch_size]
        imgs = np.stack([_load_image(p) for p in batch_paths], axis=0)
        feats = feature_extractor.predict(imgs, verbose=0)
        features_list.append(feats)

    features = np.concatenate(features_list, axis=0)

    X_train, X_temp, y_train, y_temp = train_test_split(
        features,
        labels_array,
        test_size=0.3,
        random_state=42,
        stratify=labels_array,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=42,
        stratify=y_temp,
    )

    np.savez_compressed(
        DATA_FEATURES_DIR / "features.npz",
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def _maybe_load_features():
    path = DATA_FEATURES_DIR / "features.npz"
    if path.exists():
        data = np.load(path)
        return (
            data["X_train"],
            data["X_val"],
            data["X_test"],
            data["y_train"],
            data["y_val"],
            data["y_test"],
        )
    return extract_features()


def train_ml_models() -> Dict[str, float]:
    """Train Random Forest, KNN, XGBoost on extracted features and save models + metrics."""
    X_train, X_val, X_test, y_train, y_val, y_test = _maybe_load_features()

    metrics: Dict[str, float] = {}

    # Random Forest (already good, keep as is)
    print("Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    metrics["random_forest"] = float(accuracy_score(y_test, y_pred))
    joblib.dump(rf, MODELS_DIR / "rf.pkl")
    print(f"Random Forest accuracy: {metrics['random_forest']:.4f}")

    # Feature scaling for KNN (it is sensitive to feature scale)
    print("Scaling features for KNN...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")

    # KNN: Tune k and distance metric using validation set
    print("Tuning KNN (testing k values and distance metrics)...")
    best_knn_score = 0
    best_knn_params = {"n_neighbors": 5, "weights": "uniform", "metric": "euclidean"}
    
    # Test weighted vs uniform, and different k values
    for weights in ["uniform", "distance"]:
        for k in [3, 5, 7, 9, 11, 15, 20]:
            for metric in ["euclidean", "manhattan", "minkowski"]:
                knn_temp = KNeighborsClassifier(
                    n_neighbors=k, 
                    weights=weights, 
                    metric=metric,
                    n_jobs=-1
                )
                knn_temp.fit(X_train_scaled, y_train)
                score = knn_temp.score(X_val_scaled, y_val)
                if score > best_knn_score:
                    best_knn_score = score
                    best_knn_params = {
                        "n_neighbors": k,
                        "weights": weights,
                        "metric": metric
                    }
                # Early stopping if we find a very good score
                if score > 0.85:
                    break
            if best_knn_score > 0.85:
                break
        if best_knn_score > 0.85:
            break
    
    print(f"Best KNN params: {best_knn_params} (val acc: {best_knn_score:.4f})")
    knn = KNeighborsClassifier(**best_knn_params, n_jobs=-1)
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)
    metrics["knn"] = float(accuracy_score(y_test, y_pred))
    joblib.dump(knn, MODELS_DIR / "knn.pkl")
    print(f"KNN accuracy: {metrics['knn']:.4f}")

    # XGBoost (already good, keep as is)
    print("Training XGBoost...")
    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softmax",
        num_class=len(np.unique(y_train)),
        random_state=42,
        eval_metric="mlogloss",
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    y_pred = xgb.predict(X_test)
    metrics["xgboost"] = float(accuracy_score(y_test, y_pred))
    joblib.dump(xgb, MODELS_DIR / "xgb.pkl")
    print(f"XGBoost accuracy: {metrics['xgboost']:.4f}")

    with (RESULTS_DIR / "ml_metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    print(train_ml_models())


