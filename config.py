"""Central configuration. Every script imports from here so paths/settings live in ONE place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------- Classification data ----------
CLS_DATA_DIR = ROOT / "data" / "classification"        # contains train/ valid/ test/
CLASS_NAMES = ["bird", "drone"]                          # alphabetical == Keras folder order (bird=0, drone=1)
IMG_SIZE = (224, 224)                                    # required by the project brief
BATCH_SIZE = 32
SEED = 42

# ---------- Training ----------
EPOCHS_CUSTOM = 40
EPOCHS_TRANSFER_HEAD = 10      # backbone frozen
EPOCHS_TRANSFER_FINE = 15      # backbone partially unfrozen
LR_CUSTOM = 1e-3
LR_HEAD = 1e-3
LR_FINE = 1e-5
TRANSFER_BACKBONES = ["MobileNetV2", "EfficientNetB0", "ResNet50"]

# ---------- Outputs ----------
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
REPORT_DIR = ROOT / "report"
BEST_MODEL_PATH = MODELS_DIR / "best_model.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

# ---------- YOLOv8 ----------
YOLO_DATA_DIR = ROOT / "data" / "detection"             # train/ valid/ test/ each with images/ + labels/
YOLO_YAML = YOLO_DATA_DIR / "data.yaml"
YOLO_CLASS_NAMES = ["bird", "drone"]                     # !! VERIFY against the class ids in your .txt label files
YOLO_MODEL = "yolov8n.pt"                                # n=fast, s/m = more accurate
YOLO_EPOCHS = 50
YOLO_IMGSZ = 640
YOLO_BEST_WEIGHTS = MODELS_DIR / "yolov8_best.pt"

for _d in (MODELS_DIR, RESULTS_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
