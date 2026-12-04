"""TensorFlow tests:  pytest tests/test_models.py   (skipped automatically if TF is missing)"""
import numpy as np
import pytest
from PIL import Image

tf = pytest.importorskip("tensorflow")

import config
from src.data_loader import build_augmentation
from src.models import build_custom_cnn
from src.predict import classify, preprocess_image


def test_preprocess_shape_range_and_modes():
    for mode in ("RGB", "RGBA", "L", "P"):
        x = preprocess_image(Image.fromarray((np.random.rand(300, 500, 3) * 255).astype("uint8")).convert(mode))
        assert x.shape == (1, 224, 224, 3) and x.dtype == np.float32
        assert 0.0 <= x.min() and x.max() <= 1.0


def test_augmentation_keeps_shape_and_range():
    x = tf.random.uniform((4, 224, 224, 3))
    y = build_augmentation()(x, training=True)
    assert y.shape == x.shape
    assert float(tf.reduce_min(y)) >= -1e-3 and float(tf.reduce_max(y)) <= 1.0 + 1e-3  # brightness stays in 0-1


def test_augmentation_inactive_at_inference():
    x = tf.random.uniform((2, 224, 224, 3))
    assert np.allclose(build_augmentation()(x, training=False).numpy(), x.numpy())


def test_custom_cnn_output_is_probability():
    m = build_custom_cnn()
    out = m(tf.random.uniform((3, 224, 224, 3))).numpy()
    assert out.shape == (3, 1) and ((out >= 0) & (out <= 1)).all()


def test_classify_returns_valid_label():
    m = build_custom_cnn()
    label, conf, probs = classify(m, Image.new("RGB", (416, 416), "skyblue"), config.CLASS_NAMES)
    assert label in config.CLASS_NAMES and 0.5 <= conf <= 1.0 and abs(sum(probs.values()) - 1) < 1e-5


def test_dataset_pipeline_if_data_present():
    if not (config.CLS_DATA_DIR / "test").exists():
        pytest.skip("dataset not extracted")
    from src.data_loader import make_dataset
    xb, yb = next(iter(make_dataset("test")))
    assert xb.shape[1:] == (224, 224, 3) and float(tf.reduce_max(xb)) <= 1.0 and set(np.unique(yb.numpy())) <= {0.0, 1.0}
