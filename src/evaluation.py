from pathlib import Path
from typing import Dict

import json
import matplotlib.pyplot as plt


RESULTS_DIR = Path("results")
ASSETS_DIR = Path("assets")

ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def load_all_metrics() -> Dict[str, float]:
    """Load CNN and ML metrics into a single dict of model_name -> accuracy."""
    metrics: Dict[str, float] = {}

    cnn_path = RESULTS_DIR / "cnn_metrics.json"
    if cnn_path.exists():
        with cnn_path.open() as f:
            cnn = json.load(f)
        metrics["cnn"] = float(cnn.get("test_accuracy", 0.0))

    ml_path = RESULTS_DIR / "ml_metrics.json"
    if ml_path.exists():
        with ml_path.open() as f:
            ml = json.load(f)
        for name, acc in ml.items():
            metrics[name] = float(acc)

    return metrics


def save_accuracy_bar_plot():
    """Create and save a bar plot comparing model accuracies."""
    metrics = load_all_metrics()
    if not metrics:
        return

    names = list(metrics.keys())
    values = [metrics[n] for n in names]

    plt.figure(figsize=(8, 4))
    plt.bar(names, values)
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.0)
    plt.title("Model Accuracy Comparison")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    out_path = ASSETS_DIR / "model_comparison.png"
    plt.savefig(out_path)
    plt.close()


def run_full_experiment(epochs: int = 10):
    """
    Train CNN, then train ML models on CNN features, compute metrics, and save comparison plot.
    """
    from .models_cnn import train_cnn
    from .models_ml import train_ml_models

    print("Training CNN...")
    train_cnn(epochs=epochs)
    print("Training ML models...")
    train_ml_models()
    print("Creating comparison plot...")
    save_accuracy_bar_plot()
    print("Done. Metrics stored in 'results' and plot in 'assets'.")


if __name__ == "__main__":
    run_full_experiment(epochs=3)


