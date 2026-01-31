from pathlib import Path
from typing import Dict, Tuple

import json
import tensorflow as tf

from .data_preprocessing import make_tf_datasets, IMG_HEIGHT, IMG_WIDTH


MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def build_cnn(num_classes: int) -> tf.keras.Model:
    """Build a simple CNN for tomato leaf classification."""
    inputs = tf.keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))

    # Data augmentation helps generalization (applied only during training)
    aug = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="data_augmentation",
    )

    x = aug(inputs)
    x = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    x = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    x = tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="tomato_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_cnn(
    epochs: int = 10,
) -> Tuple[tf.keras.Model, Dict[str, int]]:
    """Train the CNN and save the model and class indices."""
    train_ds, val_ds, test_ds, class_indices = make_tf_datasets()
    num_classes = len(class_indices)

    model = build_cnn(num_classes)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )

    # Save model and class indices
    model_path = MODELS_DIR / "cnn_model.h5"
    model.save(model_path)

    with (MODELS_DIR / "class_indices.json").open("w") as f:
        json.dump(class_indices, f, indent=2)

    # Evaluate on test set and save metrics
    test_loss, test_acc = model.evaluate(test_ds)
    metrics = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "epochs": epochs,
        "history": {
            "loss": [float(v) for v in history.history.get("loss", [])],
            "val_loss": [float(v) for v in history.history.get("val_loss", [])],
            "accuracy": [float(v) for v in history.history.get("accuracy", [])],
            "val_accuracy": [float(v) for v in history.history.get("val_accuracy", [])],
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "cnn_metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)

    return model, class_indices


def load_cnn_model() -> Tuple[tf.keras.Model, Dict[str, int]]:
    """Load a trained CNN model and its class indices."""
    model_path = MODELS_DIR / "cnn_model.h5"
    indices_path = MODELS_DIR / "class_indices.json"
    if not model_path.exists() or not indices_path.exists():
        raise FileNotFoundError(
            "CNN model or class_indices.json not found. "
            "Please run training first (e.g. `python main.py train`)."
        )

    model = tf.keras.models.load_model(model_path)
    with indices_path.open("r") as f:
        class_indices = json.load(f)
    return model, class_indices


def get_feature_extractor() -> tf.keras.Model:
    """
    Load the CNN and return a model that outputs features from the penultimate dense layer.
    """
    model, _ = load_cnn_model()
    # Assume the second to last layer is the 256-unit dense layer
    feature_layer = model.layers[-2].output
    feature_extractor = tf.keras.Model(inputs=model.input, outputs=feature_layer)
    return feature_extractor


if __name__ == "__main__":
    train_cnn(epochs=3)


