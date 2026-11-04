from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from image_model import build_binary_cnn, callbacks_for


IMAGE_SIZE = (128, 128)
CLASS_NAMES = ["benign", "malignant"]
LABELS = {"benign": 0, "malignant": 1}
AUTOTUNE = tf.data.AUTOTUNE


def read_case_split(csv_path: Path, images_root: Path) -> list[tuple[str, int, str]]:
    by_filename: dict[str, tuple[int, str]] = {}
    with csv_path.open(newline="", encoding="utf-8-sig") as csv_file:
        for row in csv.DictReader(csv_file):
            filename = row["filename"]
            case_id = row["case_id"]
            label_name = row["class"].strip().lower()
            if label_name not in LABELS:
                raise ValueError(f"Unknown BreaKHis label in {csv_path}: {label_name}")
            label = LABELS[label_name]
            if filename in by_filename and by_filename[filename] != (label, case_id):
                raise ValueError(f"Conflicting labels or case IDs for {filename}")
            by_filename[filename] = (label, case_id)

    items = []
    missing = []
    for filename, (label, case_id) in sorted(by_filename.items()):
        path = (images_root / filename).resolve()
        if not path.is_file():
            missing.append(str(path))
        else:
            items.append((str(path), label, case_id))
    if missing:
        raise FileNotFoundError(f"{len(missing)} BreaKHis images are missing; first missing file: {missing[0]}")
    return items


def make_dataset(
    items: list[tuple[str, int, str]],
    batch_size: int,
    *,
    shuffle: bool,
    class_weights: dict[int, float] | None = None,
) -> tf.data.Dataset:
    paths = [item[0] for item in items]
    labels = np.asarray([item[1] for item in items], dtype=np.float32)
    if class_weights:
        weights = np.asarray([class_weights[item[1]] for item in items], dtype=np.float32)
        dataset = tf.data.Dataset.from_tensor_slices((paths, labels, weights))
    else:
        dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        dataset = dataset.shuffle(min(len(items), 4096), seed=42, reshuffle_each_iteration=True)

    def decode_image(path: tf.Tensor) -> tf.Tensor:
        contents = tf.io.read_file(path)
        image = tf.io.decode_image(contents, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        return tf.cast(tf.image.resize(image, IMAGE_SIZE), tf.float32)

    if class_weights:
        def decode_weighted(path: tf.Tensor, label: tf.Tensor, weight: tf.Tensor):
            return decode_image(path), tf.reshape(label, (1,)), weight

        decode = decode_weighted
    else:
        def decode(path: tf.Tensor, label: tf.Tensor):
            return decode_image(path), tf.reshape(label, (1,))

    return dataset.map(decode, num_parallel_calls=AUTOTUNE).batch(batch_size).prefetch(AUTOTUNE)


def binary_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float | int]:
    y_true = np.asarray(y_true, dtype=np.int32).reshape(-1)
    y_pred = (np.asarray(y_score).reshape(-1) >= 0.5).astype(np.int32)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return {
        "accuracy": (tp + tn) / max(1, tp + tn + fp + fn),
        "sensitivity_malignant": tp / max(1, tp + fn),
        "specificity_benign": tn / max(1, tn + fp),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a BreaKHis benign/malignant pathology CNN from scratch.")
    parser.add_argument("--images-root", type=Path, required=True, help="Folder containing BreaKHis_v1/.")
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("models/breast_pathology/breakhis_binary.keras"))
    args = parser.parse_args()

    train_items = read_case_split(args.train_csv, args.images_root)
    test_items = read_case_split(args.test_csv, args.images_root)
    train_cases = {item[2] for item in train_items}
    test_cases = {item[2] for item in test_items}
    if train_cases & test_cases:
        raise ValueError("BreaKHis train/test case overlap detected; stop to prevent patient-level leakage.")
    if {item[0] for item in train_items} & {item[0] for item in test_items}:
        raise ValueError("BreaKHis train/test image overlap detected.")

    labels_by_case: dict[str, int] = {}
    for _, label, case_id in train_items:
        labels_by_case[case_id] = label
    case_ids = sorted(labels_by_case)
    train_case_ids, val_case_ids = train_test_split(
        case_ids,
        test_size=0.15,
        random_state=42,
        stratify=[labels_by_case[case_id] for case_id in case_ids],
    )
    train_case_set = set(train_case_ids)
    val_case_set = set(val_case_ids)
    fit_items = [item for item in train_items if item[2] in train_case_set]
    val_items = [item for item in train_items if item[2] in val_case_set]

    print("Training cases/images:", len(train_case_set), len(fit_items))
    print("Validation cases/images:", len(val_case_set), len(val_items))
    print("Test cases/images:", len(test_cases), len(test_items))
    print("Training image labels:", dict(Counter(item[1] for item in fit_items)))
    print("Test image labels:", dict(Counter(item[1] for item in test_items)))

    counts = Counter(item[1] for item in fit_items)
    total = sum(counts.values())
    class_weight = {label: total / (2 * count) for label, count in counts.items()}
    train_ds = make_dataset(fit_items, args.batch_size, shuffle=True, class_weights=class_weight)
    val_ds = make_dataset(val_items, args.batch_size, shuffle=False)
    test_ds = make_dataset(test_items, args.batch_size, shuffle=False)
    model = build_binary_cnn(IMAGE_SIZE)
    model.summary()

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        shuffle=False,
        callbacks=callbacks_for(args.output, args.output.with_name("breakhis_training.csv")),
    )

    best_model = tf.keras.models.load_model(args.output)
    y_true = np.concatenate([labels.numpy().reshape(-1) for _, labels in test_ds])
    y_score = best_model.predict(test_ds, verbose=1).reshape(-1)
    report = {
        "dataset": "BreaKHis breast histopathology images",
        "classes": ["benign", "malignant"],
        "unique_train_images": len(train_items),
        "unique_test_images": len(test_items),
        "train_cases": len(train_cases),
        "test_cases": len(test_cases),
        "test": binary_metrics(y_true, y_score),
        "threshold": 0.5,
        "warning": "Research demo evaluation only; microscopy pathology images are not mammograms.",
    }
    metrics_path = args.output.with_name("breakhis_metrics.json")
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved model: {args.output}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
