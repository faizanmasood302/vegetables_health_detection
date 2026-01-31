import os
from pathlib import Path
from typing import Tuple, List, Dict

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split


DATA_DIR = Path("New Plant Diseases Dataset(Augmented)") / "New Plant Diseases Dataset(Augmented)"
TRAIN_DIR = DATA_DIR / "train"
VALID_DIR = DATA_DIR / "valid"

IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 32


def get_class_names(base_dir: Path) -> List[str]:
    """Return sorted class names from a directory containing one subfolder per class."""
    class_names = sorted(
        [
            d.name
            for d in base_dir.iterdir()
            if d.is_dir()
        ]
    )
    return class_names


def get_image_label_pairs(base_dir: Path) -> Tuple[List[Path], List[str]]:
    """Scan a directory and collect all image paths and labels."""
    image_paths: List[Path] = []
    labels: List[str] = []

    for class_dir in base_dir.iterdir():
        if not class_dir.is_dir():
            continue
        label = class_dir.name
        for img_path in class_dir.glob("*.JPG"):
            image_paths.append(img_path)
            labels.append(label)
        for img_path in class_dir.glob("*.jpg"):
            image_paths.append(img_path)
            labels.append(label)

    return image_paths, labels


def make_tf_datasets(
    img_height: int = IMG_HEIGHT,
    img_width: int = IMG_WIDTH,
    batch_size: int = BATCH_SIZE,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, Dict[str, int]]:
    """
    Create train/validation/test tf.data.Dataset objects from the PlantVillage tomato dataset.

    The dataset already has a train/valid split. We will:
    - use TRAIN_DIR for training
    - split VALID_DIR into validation and test sets (50/50)
    """
    if not TRAIN_DIR.exists() or not VALID_DIR.exists():
        raise FileNotFoundError(
            f"Expected dataset folders at {TRAIN_DIR} and {VALID_DIR}. "
            "Please ensure the PlantVillage tomato dataset is extracted there."
        )

    class_names = get_class_names(TRAIN_DIR)
    class_indices = {name: idx for idx, name in enumerate(class_names)}

    # Training dataset using Keras utility
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        TRAIN_DIR,
        labels="inferred",
        label_mode="categorical",
        class_names=class_names,
        image_size=(img_height, img_width),
        batch_size=batch_size,
        shuffle=True,
    )
    # IMPORTANT: normalize train the same way as val/test (0..1)
    train_ds = train_ds.map(
        lambda x, y: (tf.cast(x, tf.float32) / 255.0, y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)

    # Validation + test split from VALID_DIR
    val_img_paths, val_labels = get_image_label_pairs(VALID_DIR)
    val_img_paths = np.array(val_img_paths)
    val_labels = np.array(val_labels)

    label_indices = np.array([class_indices[label] for label in val_labels])
    (
        val_paths,
        test_paths,
        val_idx,
        test_idx,
    ) = train_test_split(
        val_img_paths,
        label_indices,
        test_size=0.5,
        random_state=42,
        stratify=label_indices,
    )

    def _load_and_preprocess(path_tensor, label_tensor):
        img_raw = tf.io.read_file(path_tensor)
        img = tf.image.decode_jpeg(img_raw, channels=3)
        img = tf.image.resize(img, [img_height, img_width])
        img = img / 255.0
        label_one_hot = tf.one_hot(label_tensor, depth=len(class_names))
        return img, label_one_hot

    val_ds = tf.data.Dataset.from_tensor_slices((val_paths.astype(str), val_idx))
    val_ds = val_ds.map(_load_and_preprocess).batch(batch_size).prefetch(
        tf.data.AUTOTUNE
    )

    test_ds = tf.data.Dataset.from_tensor_slices((test_paths.astype(str), test_idx))
    test_ds = test_ds.map(_load_and_preprocess).batch(batch_size).prefetch(
        tf.data.AUTOTUNE
    )

    return train_ds, val_ds, test_ds, class_indices


def get_num_classes() -> int:
    """Utility to get number of classes from TRAIN_DIR."""
    return len(get_class_names(TRAIN_DIR))


if __name__ == "__main__":
    # Simple sanity check when running this file directly
    train_ds, val_ds, test_ds, class_indices = make_tf_datasets()
    print("Classes:", class_indices)
    print("Train batches:", len(train_ds))
    print("Val batches:", len(val_ds))
    print("Test batches:", len(test_ds))


