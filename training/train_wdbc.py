from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the structured-measurement model on Wisconsin data.")
    parser.add_argument("--output", type=Path, default=Path("models/data_based/wdbc_pipeline.joblib"))
    args = parser.parse_args()

    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data
    y = dataset.target
    # scikit-learn's original class order is malignant=0, benign=1.
    label_names = {int(index): str(name) for index, name in enumerate(dataset.target_names)}
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42),
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
    evaluation = {
        "test_samples": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "malignant_sensitivity": float(recall_score(y_test, y_pred, pos_label=0)),
        "malignant_precision": float(precision_score(y_test, y_pred, pos_label=0, zero_division=0)),
        "confusion_matrix_rows_true_malignant_benign_columns_pred_malignant_benign": matrix.tolist(),
    }

    # Train the shipped predictor on all labeled examples after recording a held-out estimate.
    model.fit(X, y)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output)
    feature_ranges = {
        name: {
            "min": float(X[name].min()),
            "max": float(X[name].max()),
            "median": float(X[name].median()),
        }
        for name in X.columns
    }
    metadata = {
        "dataset": "Wisconsin Diagnostic Breast Cancer (WDBC)",
        "source": "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
        "samples": int(len(X)),
        "features": list(X.columns),
        "feature_ranges": feature_ranges,
        "label_names": label_names,
        "class_counts": {label_names[int(k)]: int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "evaluation": evaluation,
        "warning": "Research demo only; not a patient-risk score or clinical diagnosis.",
    }
    metadata_path = args.output.with_name("wdbc_metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(f"Saved model: {args.output}")
    print(f"Saved metadata: {metadata_path}")


if __name__ == "__main__":
    main()
