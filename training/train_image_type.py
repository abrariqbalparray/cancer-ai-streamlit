"""Fit the upload classifier from JPEG/PNG files organized by split and type."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from image_type_filter import CLASSES, build_encoder, features


def load_split(root, encoder, seen):
    vectors, labels = [], []
    split_digests = set()
    for index, label in enumerate(CLASSES):
        paths = sorted((root / label).rglob("*"))
        for path in paths:
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg"} or not path.is_file():
                continue
            digest = hashlib.sha256(path.read_bytes()).digest()
            if digest in seen or digest in split_digests:
                continue
            split_digests.add(digest)
            with Image.open(path) as image:
                vectors.append(features(encoder, image))
            labels.append(index)
        if index not in labels:
            raise ValueError(f"Missing unique images for {label} in {root}.")
    seen.update(split_digests)
    return np.asarray(vectors), np.asarray(labels)


def evaluate(model, inputs, labels, threshold):
    scores = model.predict_proba(inputs)
    decisions = scores.argmax(axis=1)
    confident = scores.max(axis=1) >= threshold
    report = {}
    for i, label in enumerate(CLASSES):
        correct_type = labels == i
        accepted_as_type = (decisions == i) & confident
        report[label] = {
            "correct_accepts": int((correct_type & accepted_as_type).sum()),
            "examples": int(correct_type.sum()),
            "wrong_accepts": int((~correct_type & accepted_as_type).sum()),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path("models/image_type"))
    parser.add_argument("--threshold", type=float, default=0.90)
    args = parser.parse_args()
    if not 0.5 <= args.threshold < 1:
        parser.error("--threshold must be at least 0.5 and below 1")
    encoder = build_encoder(args.model_dir / "mobilenetv2.onnx")
    seen = set()
    x_train, y_train = load_split(args.dataset / "train", encoder, seen)
    x_test, y_test = load_split(args.dataset / "test", encoder, seen)
    model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500)
    model.fit(x_train, y_train)
    metrics = evaluate(model, x_test, y_test, args.threshold)
    artifact = {
        "classes": list(CLASSES), "threshold": args.threshold,
        "weights": model.coef_.tolist(), "offset": model.intercept_.tolist(),
        "held_out_results": metrics,
    }
    output = args.model_dir / "classifier.json"
    output.write_text(json.dumps(artifact, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
