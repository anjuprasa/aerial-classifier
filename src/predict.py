"""Inference helpers shared by the Streamlit app, tests and CLI.
Preprocessing is IDENTICAL to training: RGB -> resize 224x224 (bilinear) -> float32 / 255."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

import config


def preprocess_image(img: Image.Image) -> np.ndarray:
    """PIL image -> array (1, 224, 224, 3) float32 in [0, 1]. Handles RGBA / grayscale / palette inputs."""
    import tensorflow as tf
    img = img.convert("RGB")
    arr = tf.image.resize(np.asarray(img, dtype=np.float32), config.IMG_SIZE, method="bilinear").numpy()
    return (arr / 255.0)[None, ...].astype(np.float32)


def load_classifier(path=config.BEST_MODEL_PATH):
    import tensorflow as tf
    return tf.keras.models.load_model(path)


def load_class_names(path=config.CLASS_NAMES_PATH):
    return json.loads(Path(path).read_text()) if Path(path).exists() else config.CLASS_NAMES


def classify(model, img: Image.Image, class_names=None):
    """Returns (label, confidence_of_label, {class: prob}). Sigmoid output = P(drone)."""
    class_names = class_names or load_class_names()
    p_drone = float(model.predict(preprocess_image(img), verbose=0).ravel()[0])
    probs = {class_names[0]: 1 - p_drone, class_names[1]: p_drone}
    label = class_names[1] if p_drone >= 0.5 else class_names[0]
    return label, probs[label], probs


def load_detector(path=config.YOLO_BEST_WEIGHTS):
    from ultralytics import YOLO
    return YOLO(str(path))


def detect(detector, img: Image.Image, conf: float = 0.25):
    """Returns (annotated RGB numpy image, list of dicts {label, confidence, box_xyxy})."""
    res = detector.predict(np.asarray(img.convert("RGB")), conf=conf, verbose=False)[0]
    annotated = res.plot()[:, :, ::-1]            # BGR -> RGB
    dets = [{"label": res.names[int(b.cls)], "confidence": float(b.conf), "box_xyxy": [float(v) for v in b.xyxy[0]]}
            for b in res.boxes]
    return annotated, dets


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("image")
    a = ap.parse_args()
    im = Image.open(a.image)
    print(classify(load_classifier(), im))
