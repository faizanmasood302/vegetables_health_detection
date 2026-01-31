"""
Entry point for the tomato leaf disease detection project.

Usage:
    python main.py train   # train CNN and ML models, save metrics
    python main.py ui      # launch Streamlit UI
"""

import argparse
import subprocess
import sys

from src.evaluation import run_full_experiment


def main():
    parser = argparse.ArgumentParser(
        description="Tomato leaf disease detection (CNN + ML models)."
    )
    parser.add_argument(
        "command",
        choices=["train", "ui"],
        help="What to run: 'train' to train models, 'ui' to launch Streamlit app.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of epochs for CNN training (only for 'train').",
    )

    args = parser.parse_args()

    if args.command == "train":
        run_full_experiment(epochs=args.epochs)
    elif args.command == "ui":
        # Launch Streamlit pointing to the app
        cmd = [sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py"]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

