from pathlib import Path
from typing import Dict

import io
import json

import joblib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from src.models_cnn import load_cnn_model, get_feature_extractor
from src.evaluation import load_all_metrics
from src.data_preprocessing import IMG_HEIGHT, IMG_WIDTH


MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")


def load_ml_models():
    models: Dict[str, object] = {}
    scaler_path = MODELS_DIR / "scaler.pkl"
    scaler = None
    if scaler_path.exists():
        scaler = joblib.load(scaler_path)
    
    for name, filename in [
        ("random_forest", "rf.pkl"),
        ("knn", "knn.pkl"),
        ("xgboost", "xgb.pkl"),
    ]:
        path = MODELS_DIR / filename
        if path.exists():
            models[name] = joblib.load(path)
    return models, scaler


def preprocess_image(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB")
    img = img.resize((IMG_WIDTH, IMG_HEIGHT))
    arr = np.array(img).astype("float32") / 255.0
    return arr


def main():
    st.title("Tomato Leaf Disease Detection")
    st.write(
        "CNN (TensorFlow/Keras) + classic ML models (Random Forest, KNN, XGBoost)"
    )

    tab1, tab2 = st.tabs(["Model Accuracies", "Image Prediction Demo"])

    with tab1:
        st.header("Model Accuracy Comparison")
        metrics = load_all_metrics()
        if not metrics:
            st.warning(
                "No metrics found. Please run training first (e.g. `python main.py train`)."
            )
        else:
            st.write("Test accuracies for each model:")
            st.dataframe(
                {
                    "model": list(metrics.keys()),
                    "accuracy": list(metrics.values()),
                }
            )
            st.bar_chart(metrics)

            plot_path = Path("assets") / "model_comparison.png"
            if plot_path.exists():
                st.image(str(plot_path), caption="Model accuracy comparison")

    with tab2:
        st.header("Upload Tomato Leaf Image")
        uploaded = st.file_uploader(
            "Upload a tomato leaf image (JPG/JPEG/PNG)", type=["jpg", "jpeg", "png"]
        )

        if uploaded is not None:
            image = Image.open(io.BytesIO(uploaded.read()))
            st.image(image, caption="Uploaded image", use_column_width=True)

            try:
                cnn_model, class_indices = load_cnn_model()
                idx_to_class = {v: k for k, v in class_indices.items()}
            except FileNotFoundError as e:
                st.error(str(e))
                return

            arr = preprocess_image(image)
            batch = np.expand_dims(arr, axis=0)

            # CNN prediction
            probs = cnn_model.predict(batch, verbose=0)[0]
            pred_idx = int(np.argmax(probs))
            pred_class = idx_to_class[pred_idx]
            confidence = float(probs[pred_idx])
            st.subheader("CNN Prediction")
            st.write(f"**Predicted class: {pred_class}** (Confidence: {confidence:.2%})")
            
            # Show all probabilities sorted by confidence
            prob_dict = {idx_to_class[i]: float(p) for i, p in enumerate(probs)}
            sorted_probs = dict(sorted(prob_dict.items(), key=lambda x: x[1], reverse=True))
            st.write("All class probabilities:")
            st.json(sorted_probs)

            # Feature extractor + ML models
            feature_extractor = get_feature_extractor()
            feats = feature_extractor.predict(batch, verbose=0)

            ml_models, scaler = load_ml_models()
            if not ml_models:
                st.warning(
                    "No ML models found in `models/`. Train them first via `python main.py train`."
                )
            else:
                st.subheader("Classic ML Model Predictions (on CNN features)")
                # Models that need scaling: KNN
                needs_scaling = {"knn"}
                
                for name, model in ml_models.items():
                    if name in needs_scaling and scaler is not None:
                        feats_scaled = scaler.transform(feats)
                        pred = model.predict(feats_scaled)[0]
                    else:
                        pred = model.predict(feats)[0]
                    pred_class_ml = idx_to_class[int(pred)]
                    st.write(f"- **{name}** predicts: `{pred_class_ml}`")


if __name__ == "__main__":
    main()


