"""Train / validate / run inference with YOLOv8.
    python -m src.train_yolo                 # train + validate + predict on test images
    python -m src.train_yolo --epochs 5 --model yolov8n.pt --device cpu
Best weights are copied to models/yolov8_best.pt (used by Streamlit)."""
import argparse
import shutil

from ultralytics import YOLO

import config
from src.utils import save_json

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.YOLO_MODEL)
    ap.add_argument("--epochs", type=int, default=config.YOLO_EPOCHS)
    ap.add_argument("--imgsz", type=int, default=config.YOLO_IMGSZ)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="0 for first GPU, 'cpu' for CPU (default: auto)")
    a = ap.parse_args()
    if not config.YOLO_YAML.exists():
        raise SystemExit("Run `python -m src.prepare_yolo` first.")

    model = YOLO(a.model)
    model.train(data=str(config.YOLO_YAML), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                project=str(config.RESULTS_DIR / "yolo"), name="train", exist_ok=True, patience=15,
                seed=config.SEED, plots=True)
    best = config.RESULTS_DIR / "yolo" / "train" / "weights" / "best.pt"
    shutil.copy(best, config.YOLO_BEST_WEIGHTS)

    best_model = YOLO(str(config.YOLO_BEST_WEIGHTS))
    out = {}
    for split in ("val", "test"):                                   # validate on valid AND held-out test split
        m = best_model.val(data=str(config.YOLO_YAML), split=split, imgsz=a.imgsz, device=a.device,
                           project=str(config.RESULTS_DIR / "yolo"), name=f"eval_{split}", exist_ok=True)
        out[split] = {"precision": float(m.box.mp), "recall": float(m.box.mr), "mAP50": float(m.box.map50),
                      "mAP50-95": float(m.box.map), "per_class_mAP50-95": [float(x) for x in m.box.maps]}
    save_json(out, config.RESULTS_DIR / "yolo_metrics.json")
    best_model.predict(source=str(config.YOLO_DATA_DIR / "test" / "images"), conf=0.25, save=True, max_det=20,
                       project=str(config.RESULTS_DIR / "yolo"), name="predict_test", exist_ok=True,
                       device=a.device)
    print(out)
