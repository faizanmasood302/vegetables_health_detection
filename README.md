Tomato Leaf Disease Detection
=============================

This project detects tomato leaf diseases using:

- A **CNN model (TensorFlow/Keras)** for image-based classification.
- **Four classic ML models** (Random Forest, KNN, SVM, XGBoost) trained on **features extracted from the CNN**.
- A **Streamlit UI** to:
  - Compare test accuracies of all models.
  - Upload a tomato leaf image and see predictions from each model.

## Dataset

The project expects the PlantVillage tomato leaf dataset extracted under:

- `archive/New Plant Diseases Dataset(Augmented)/train/...`
- `archive/New Plant Diseases Dataset(Augmented)/valid/...`

with one subfolder per tomato class (e.g. `Tomato___Early_blight`, `Tomato___healthy`, etc.).

## Setup

1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies (using `pyproject.toml`):

```bash
pip install -e .
```

or directly:

```bash
pip install tensorflow scikit-learn xgboost joblib streamlit numpy pandas matplotlib pillow
```

## How to run training

From the project root:

```bash
python main.py train
```

This will:

- Train the CNN on the tomato dataset.
- Use the CNN as a feature extractor.
- Train Random Forest, KNN, SVM and XGBoost on the extracted features.
- Save metrics under `results/` and models under `models/`.

## How to launch the UI

After training, run:

```bash
python main.py ui
```

This opens a Streamlit web app where you can:

- See a table & bar chart of model accuracies.
- Upload an image and see predictions by the CNN and each ML model.

