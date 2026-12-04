"""YOLOv8 data check. The brief's object-detection dataset (images + .txt labels) must be downloaded
MANUALLY from Google Drive and placed in data/detection/ with this layout:

    data/detection/train/images  train/labels
    data/detection/valid/images  valid/labels
    data/detection/test/images   test/labels

Run:  python -m src.prepare_yolo            # validate + write data.yaml
      python -m src.prepare_yolo --fix      # also repair out-of-range coords / drop malformed lines"""
import argparse

import config
from src.utils import save_json, validate_yolo_dataset, write_yolo_yaml

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--fix", action="store_true")
    a = ap.parse_args()
    if not (config.YOLO_DATA_DIR / "train" / "labels").exists():
        raise SystemExit(f"Labels not found in {config.YOLO_DATA_DIR}/train/labels - download the object "
                         "detection dataset from the Drive link in the brief (see README, 'Manual steps').")
    rep = validate_yolo_dataset(config.YOLO_DATA_DIR, len(config.YOLO_CLASS_NAMES), fix=a.fix)
    save_json(rep, config.RESULTS_DIR / "yolo_label_audit.json")
    for s, i in rep["splits"].items():
        print(s, {k: v for k, v in i.items() if not isinstance(v, list)},
              "| images w/o label:", len(i["images_without_label"]), "| labels w/o image:", len(i["labels_without_image"]))
    print("class histogram (id: boxes):", rep["class_hist"])
    print("problems found:", len(rep["problems"]), rep["problems"][:5])
    print(">> CHECK that class id 0 / 1 really mean", config.YOLO_CLASS_NAMES, "(look at a few labelled images).")
    print("data.yaml ->", write_yolo_yaml(config.YOLO_DATA_DIR, config.YOLO_CLASS_NAMES, config.YOLO_YAML))
