"""
evaluate.py
===========
Standalone evaluation of the trained model against a held-out split of the
dataset. Reports the required metrics — Accuracy, Precision, Recall, F1 and the
Confusion Matrix — and (optionally) renders the confusion matrix to a PNG.

    python evaluate.py            # text report
    python evaluate.py --plot     # also save models/confusion_matrix.png
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from utils import (
    CLASS_NAMES,
    DATASET_CSV,
    FEATURE_COLUMNS,
    MODELS_DIR,
    get_logger,
    load_artifacts,
)

logger = get_logger("evaluate")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained fatigue model.")
    parser.add_argument("--plot", action="store_true", help="Save a confusion-matrix PNG.")
    args = parser.parse_args()

    if not DATASET_CSV.exists():
        raise FileNotFoundError("Dataset missing. Run data_collection.py first.")

    model, scaler, encoder = load_artifacts()
    df = pd.read_csv(DATASET_CSV)

    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y = encoder.transform(df["fatigue_label"].to_numpy())

    # Recreate the same held-out split used during training.
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_test_s = scaler.transform(X_test)
    y_pred = model.predict(X_test_s)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    print("\n=========== DRIVER FATIGUE MODEL — EVALUATION ===========")
    print(f"  Samples (test) : {len(y_test)}")
    print(f"  Accuracy       : {acc:.4f}")
    print(f"  Precision (M)  : {prec:.4f}")
    print(f"  Recall    (M)  : {rec:.4f}")
    print(f"  F1-score  (M)  : {f1:.4f}")
    print("---------------------------------------------------------")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, zero_division=0))
    print("Confusion matrix (rows=true, cols=pred):")
    print(pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_string())
    print("=========================================================\n")

    if args.plot:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
            fig, ax = plt.subplots(figsize=(5, 4))
            disp.plot(ax=ax, cmap="Blues", colorbar=False)
            ax.set_title("Driver Fatigue — Confusion Matrix")
            out = MODELS_DIR / "confusion_matrix.png"
            fig.tight_layout()
            fig.savefig(out, dpi=120)
            logger.info("Saved confusion-matrix plot -> %s", out)
        except ImportError:
            logger.warning("matplotlib not installed; skipping --plot.")


if __name__ == "__main__":
    main()
