"""
train_model.py
==============
Trains and compares three classifiers on the fatigue dataset:

    * RandomForestClassifier
    * SVC (RBF kernel)
    * LogisticRegression

Pipeline:
    1. Load ``fatigue_dataset.csv`` (auto-generates a synthetic one if missing).
    2. Standardise features, stratified train/test split.
    3. Fit each model, evaluate Accuracy / Precision / Recall / F1.
    4. Select the best model by macro-F1.
    5. Persist the winning model, the fitted scaler and the label encoder with
       ``joblib`` into ``backend/models/`` and write ``metrics.json``.

The dataset is intentionally noisy, so expected accuracy lands in a realistic
academic band (~0.74-0.82) rather than an implausible 0.99.
"""

from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from utils import (
    CLASS_NAMES,
    CONF_MATRIX_PATH,
    DATASET_CSV,
    ENCODER_PATH,
    FEATURE_COLUMNS,
    METRICS_PATH,
    MODEL_PATH,
    SCALER_PATH,
    get_logger,
)

logger = get_logger("train_model")


def _build_models() -> dict:
    """Instantiate the candidate classifiers with sensible, non-overfit params."""
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=180,
            max_depth=9,
            min_samples_leaf=6,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "SVM": SVC(
            kernel="rbf",
            C=2.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=42,
        ),
        "LogisticRegression": LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
    }


def load_dataset() -> pd.DataFrame:
    """Load the dataset, generating a synthetic one on first run."""
    if not DATASET_CSV.exists():
        logger.warning("Dataset not found — generating a synthetic one.")
        from data_collection import generate_synthetic, save_dataset

        save_dataset(generate_synthetic(4500))
    df = pd.read_csv(DATASET_CSV)
    logger.info("Loaded %d samples from %s", len(df), DATASET_CSV)
    return df


def evaluate_model(name: str, model, X_test, y_test) -> dict:
    """Compute the required evaluation metrics for a fitted model."""
    y_pred = model.predict(X_test)
    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
    }
    return metrics, y_pred


def main() -> None:
    df = load_dataset()

    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    encoder = LabelEncoder().fit(CLASS_NAMES)
    y = encoder.transform(df["fatigue_label"].to_numpy())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    results: list[dict] = []
    fitted: dict = {}
    logger.info("Training and comparing %d classifiers...", len(_build_models()))

    for name, model in _build_models().items():
        t0 = time.time()
        model.fit(X_train_s, y_train)
        cv = cross_val_score(model, X_train_s, y_train, cv=5, scoring="f1_macro")
        metrics, _ = evaluate_model(name, model, X_test_s, y_test)
        metrics["cv_f1_mean"] = float(cv.mean())
        metrics["cv_f1_std"] = float(cv.std())
        metrics["train_seconds"] = round(time.time() - t0, 2)
        results.append(metrics)
        fitted[name] = model
        logger.info(
            "%-18s acc=%.3f  precision=%.3f  recall=%.3f  f1=%.3f  (cv_f1=%.3f±%.3f)",
            name, metrics["accuracy"], metrics["precision"],
            metrics["recall"], metrics["f1"], metrics["cv_f1_mean"], metrics["cv_f1_std"],
        )

    # --- Select winner by macro-F1 --------------------------------------
    best = max(results, key=lambda m: m["f1"])
    best_name = best["model"]
    best_model = fitted[best_name]
    logger.info("Best model: %s (F1=%.3f, accuracy=%.3f)",
                best_name, best["f1"], best["accuracy"])

    # --- Detailed report + confusion matrix on the winner ---------------
    y_pred = best_model.predict(X_test_s)
    report = classification_report(
        y_test, y_pred, target_names=CLASS_NAMES, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred)
    logger.info("Classification report (%s):\n%s", best_name, report)
    logger.info("Confusion matrix (rows=true, cols=pred):\n%s", cm)

    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(CONF_MATRIX_PATH)

    # --- Persist artefacts ----------------------------------------------
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(encoder, ENCODER_PATH)

    metrics_payload = {
        "best_model": best_name,
        "classes": CLASS_NAMES,
        "features": FEATURE_COLUMNS,
        "n_samples": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "comparison": results,
        "best": best,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    logger.info("Saved model -> %s", MODEL_PATH)
    logger.info("Saved scaler -> %s", SCALER_PATH)
    logger.info("Saved encoder -> %s", ENCODER_PATH)
    logger.info("Saved metrics -> %s", METRICS_PATH)


if __name__ == "__main__":
    main()
