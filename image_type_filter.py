from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageOps


CLASSES = ("brain_mri", "breast_pathology", "other")


def build_encoder(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def features(encoder, image):
    image = ImageOps.exif_transpose(image).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    pixels = np.asarray(image, dtype=np.float32) / np.float32(255)
    normalized = (pixels - np.array([.485, .456, .406], dtype=np.float32)) / np.array(
        [.229, .224, .225], dtype=np.float32
    )
    batch = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])
    return encoder.run(None, {"data": batch})[0][0]


class ImageTypeFilter:
    def __init__(self, directory: Path):
        config = json.loads((directory / "classifier.json").read_text())
        if config["classes"] != list(CLASSES):
            raise ValueError("Image-type model has unexpected labels.")
        self.threshold = float(config["threshold"])
        self.weights = np.asarray(config["weights"])
        self.offset = np.asarray(config["offset"])
        self.encoder = build_encoder(directory / "mobilenetv2.onnx")

    def classify(self, image):
        logits = self.weights @ features(self.encoder, image) + self.offset
        if not np.isfinite(logits).all():
            return None, 0.0
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        index = int(probabilities.argmax())
        return CLASSES[index], float(probabilities[index])

    def accepts(self, image, expected):
        label, score = self.classify(image)
        return label == expected and score >= self.threshold
