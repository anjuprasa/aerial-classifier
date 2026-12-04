"""Tests that need no TensorFlow:  pytest tests/test_utils.py"""
import numpy as np
from PIL import Image

import config
from src.utils import (audit_classification_dataset, compute_class_weights, validate_yolo_dataset,
                       write_yolo_yaml)


def _img(path, size=(64, 64), noise=True, mode="RGB"):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (np.random.rand(size[1], size[0], 3) * 255).astype("uint8") if noise else np.zeros((size[1], size[0], 3), "uint8")
    Image.fromarray(arr).convert(mode).save(path)


def _tiny_cls_dataset(root):
    for split in ("train", "valid", "test"):
        for cls in config.CLASS_NAMES:
            for i in range(3):
                _img(root / split / cls / f"{cls}_{i}.jpg")


def test_audit_clean_dataset(tmp_path):
    _tiny_cls_dataset(tmp_path)
    rep = audit_classification_dataset(tmp_path, config.CLASS_NAMES)
    assert rep["counts"]["train"] == {"bird": 3, "drone": 3}
    assert rep["corrupt"] == [] and rep["exact_duplicates_across_splits"] == 0


def test_audit_detects_and_quarantines_corrupt_and_blank(tmp_path):
    _tiny_cls_dataset(tmp_path)
    (tmp_path / "train/bird/broken.jpg").write_bytes(b"not an image")
    _img(tmp_path / "train/drone/blank.jpg", noise=False)
    rep = audit_classification_dataset(tmp_path, config.CLASS_NAMES, fix=True)
    assert len(rep["corrupt"]) == 1 and len(rep["blank_images"]) == 1 and rep["quarantined"] == 2
    assert not (tmp_path / "train/bird/broken.jpg").exists()
    assert (tmp_path / "_quarantine/broken.jpg").exists()          # moved, not deleted


def test_audit_detects_cross_split_duplicate(tmp_path):
    _tiny_cls_dataset(tmp_path)
    (tmp_path / "test/bird/copy.jpg").write_bytes((tmp_path / "train/bird/bird_0.jpg").read_bytes())
    assert audit_classification_dataset(tmp_path, config.CLASS_NAMES)["exact_duplicates_across_splits"] == 1


def test_class_weights_balance():
    w = compute_class_weights({"bird": 1414, "drone": 1248}, ["bird", "drone"])
    assert w[1] > w[0]                                              # minority class weighted higher
    assert abs(sum(w[i] * n for i, n in enumerate([1414, 1248])) - 2662) < 1e-6


def _yolo_tree(root, label_lines):
    _img(root / "train/images/a.jpg")
    (root / "train/labels").mkdir(parents=True, exist_ok=True)
    (root / "train/labels/a.txt").write_text(label_lines)


def test_yolo_validator_flags_problems_and_fixes(tmp_path):
    _yolo_tree(tmp_path, "0 0.5 0.5 0.2 0.2\n5 0.5 0.5 0.2 0.2\n1 0.95 0.5 0.3 0.2\nabc\n")
    rep = validate_yolo_dataset(tmp_path, n_classes=2, fix=True)
    assert rep["splits"]["train"]["boxes"] == 2                     # valid line + clipped line kept
    assert len(rep["problems"]) == 3                                # bad class id, bad coords, malformed
    again = validate_yolo_dataset(tmp_path, n_classes=2)
    assert again["problems"] == []                                  # file was repaired


def test_yolo_validator_reports_missing_labels(tmp_path):
    _yolo_tree(tmp_path, "0 0.5 0.5 0.2 0.2\n")
    _img(tmp_path / "train/images/b.jpg")
    assert validate_yolo_dataset(tmp_path, 2)["splits"]["train"]["images_without_label"] == ["b"]


def test_yaml_written(tmp_path):
    p = write_yolo_yaml(tmp_path, ["bird", "drone"], tmp_path / "data.yaml")
    txt = p.read_text()
    assert "nc: 2" in txt and "0: bird" in txt and "1: drone" in txt
