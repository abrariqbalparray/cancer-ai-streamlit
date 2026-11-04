from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from train_breast_pathology import make_dataset, read_case_split
from train_brain_mri import CLASS_NAMES as MRI_CLASS_NAMES
from train_brain_mri import IMAGE_SIZE as MRI_IMAGE_SIZE


def image_embeddings(model_path: Path, dataset: tf.data.Dataset) -> tuple[np.ndarray, np.ndarray]:
    model = tf.keras.models.load_model(model_path)
    extractor = tf.keras.Model(model.input, model.get_layer("positive_class_score").input)
    embeddings: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for images, batch_labels in dataset:
        embeddings.append(np.asarray(extractor(images, training=False)))
        labels.append(np.asarray(batch_labels).reshape(-1))
    if not embeddings:
        raise ValueError("No training images were found for filter calibration.")
    return np.concatenate(embeddings).astype(np.float32), np.concatenate(labels).astype(np.int32)


def build_reference(embeddings: np.ndarray, labels: np.ndarray, class_names: list[str]) -> dict[str, object]:
    means = []
    for class_id, class_name in enumerate(class_names):
        class_features = embeddings[labels == class_id]
        if not len(class_features):
            raise ValueError(f"No training images found for class: {class_name}")
        means.append(class_features.mean(axis=0))

    pooled_variance = np.maximum(embeddings.var(axis=0), 1e-4)
    class_means = np.stack(means)
    distances = np.min(
        np.mean(np.square(embeddings[:, None, :] - class_means[None, :, :]) / pooled_variance, axis=2),
        axis=1,
    )
    threshold = float(np.quantile(distances, 0.99))
    return {
        "class_names": class_names,
        "class_means": class_means.tolist(),
        "pooled_variance": pooled_variance.tolist(),
        "distance_threshold": threshold,
        "calibration_images": int(len(embeddings)),
        "calibration_quantile": 0.99,
        "method": "Nearest class-centroid distance in the trained image embedding, scaled by pooled training variance.",
        "warning": (
            "Research input compatibility screen only. The cutoff is calibrated on training images and is not a validated "
            "medical-modality classifier; passing does not prove that an image is an MRI, histopathology, or cancer-positive."
        ),
    }


def brain_dataset(dataset_root: Path, batch_size: int) -> tf.data.Dataset:
    train_dir = dataset_root / "Training"
    for class_name in MRI_CLASS_NAMES:
        if not (train_dir / class_name).is_dir():
            raise FileNotFoundError(f"Expected class folder: {train_dir / class_name}")
    return tf.keras.utils.image_dataset_from_directory(
        train_dir,
        class_names=MRI_CLASS_NAMES,
        labels="inferred",
        label_mode="binary",
        image_size=MRI_IMAGE_SIZE,
        batch_size=batch_size,
        shuffle=False,
    ).prefetch(tf.data.AUTOTUNE)


def breast_dataset(images_root: Path, train_csv: Path, batch_size: int) -> tf.data.Dataset:
    items = read_case_split(train_csv, images_root)
    return make_dataset(items, batch_size, shuffle=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate a conservative image compatibility screen from a trained portal model's training images."
    )
    parser.add_argument("--portal", choices=("brain", "breast"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, help="Brain dataset root containing Training/ and Testing/.")
    parser.add_argument("--images-root", type=Path, help="BreaKHis image root.")
    parser.add_argument("--train-csv", type=Path, help="Deduplicated BreaKHis training split CSV.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if args.portal == "brain":
        if not args.dataset_root:
            parser.error("--dataset-root is required for --portal brain")
        dataset = brain_dataset(args.dataset_root, args.batch_size)
        class_names = MRI_CLASS_NAMES
    else:
        if not args.images_root or not args.train_csv:
            parser.error("--images-root and --train-csv are required for --portal breast")
        dataset = breast_dataset(args.images_root, args.train_csv, args.batch_size)
        class_names = ["benign", "malignant"]

    embeddings, labels = image_embeddings(args.model, dataset)
    reference = build_reference(embeddings, labels, class_names)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reference, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "portal": args.portal,
                "calibration_images": reference["calibration_images"],
                "distance_threshold": reference["distance_threshold"],
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
