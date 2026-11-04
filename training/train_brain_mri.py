from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from image_model import build_binary_cnn, callbacks_for


IMAGE_SIZE = (128, 128)
CLASS_NAMES = ["no tumor", "tumor"]
AUTOTUNE = tf.data.AUTOTUNE


def binary_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float | int]:
    y_true = np.asarray(y_true, dtype=np.int32).reshape(-1)
    y_pred = (np.asarray(y_score).reshape(-1) >= 0.5).astype(np.int32)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return {
        "accuracy": (tp + tn) / max(1, tp + tn + fp + fn),
        "sensitivity_tumor": tp / max(1, tp + fn),
        "specificity_no_tumor": tn / max(1, tn + fp),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
    }


def dataset_at(path: Path, *, subset: str | None, batch_size: int, seed: int) -> tf.data.Dataset:
    dataset = tf.keras.utils.image_dataset_from_directory(
        path,
        class_names=CLASS_NAMES,
        labels="inferred",
        label_mode="binary",
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        shuffle=subset == "training",
        seed=seed,
        validation_split=0.15 if subset else None,
        subset=subset,
    )
    return dataset.prefetch(AUTOTUNE)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a brain MRI tumor/no-tumor CNN from scratch.")
    parser.add_argument("--dataset-root", type=Path, required=True, help="Folder containing Training/ and Testing/.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("models/brain_mri/brain_binary.keras"))
    args = parser.parse_args()

    train_dir = args.dataset_root / "Training"
    test_dir = args.dataset_root / "Testing"
    for split in (train_dir, test_dir):
        if not split.is_dir() or any(not (split / name).is_dir() for name in CLASS_NAMES):
            raise FileNotFoundError(
                f"Expected {split} with class folders named exactly: {', '.join(CLASS_NAMES)}"
            )

    train_ds = dataset_at(train_dir, subset="training", batch_size=args.batch_size, seed=42)
    val_ds = dataset_at(train_dir, subset="validation", batch_size=args.batch_size, seed=42)
    test_ds = dataset_at(test_dir, subset=None, batch_size=args.batch_size, seed=42)

    model = build_binary_cnn(IMAGE_SIZE)
    model.summary()
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        shuffle=False,
        callbacks=callbacks_for(args.output, args.output.with_name("brain_mri_training.csv")),
    )

    best_model = tf.keras.models.load_model(args.output)
    y_true = np.concatenate([labels.numpy().reshape(-1) for _, labels in test_ds])
    y_score = best_model.predict(test_ds, verbose=1).reshape(-1)
    report = {
        "dataset": "Brain Tumor MRI Dataset (binary tumor/no tumor)",
        "classes": CLASS_NAMES,
        "test": binary_metrics(y_true, y_score),
        "threshold": 0.5,
        "warning": "Research demo evaluation only; test split patient independence is not documented.",
    }
    metrics_path = args.output.with_name("brain_mri_metrics.json")
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved model: {args.output}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
