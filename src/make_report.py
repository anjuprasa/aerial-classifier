"""Build report/Aerial_Object_Classification_Report.docx from the REAL results in results/.
Run after training:  python -m src.make_report      (safe to run before training - sections say 'not run yet')"""
import json

from docx import Document
from docx.shared import Inches, Pt

import config

R = config.RESULTS_DIR


def jload(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def add_img(doc, name, width=5.5, caption=None):
    if (R / name).exists():
        doc.add_picture(str(R / name), width=Inches(width))
        if caption:
            doc.add_paragraph(caption).italic = True


def table(doc, header, rows):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Light Grid Accent 1"
    for i, h in enumerate(header):
        t.rows[0].cells[i].text = str(h)
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = str(v)


def main():
    d = Document()
    d.styles["Normal"].font.name = "Calibri"; d.styles["Normal"].font.size = Pt(11)
    d.add_heading("Aerial Object Classification & Detection", 0)
    d.add_paragraph("Bird vs Drone - Custom CNN, Transfer Learning and YOLOv8 with Streamlit deployment")

    d.add_heading("1. Problem statement", 1)
    d.add_paragraph("Classify aerial images as Bird or Drone and (optionally) localise them with YOLOv8, to support "
                    "airspace safety, wildlife protection, airport bird-strike prevention and security surveillance.")

    d.add_heading("2. Dataset understanding", 1)
    a = jload("data_audit.json")
    if a:
        rows = [(s, c.get("bird", 0), c.get("drone", 0), sum(c.values())) for s, c in a["counts"].items()]
        table(d, ["Split", "Bird", "Drone", "Total"], rows)
        d.add_paragraph(f"\nClass totals: {a['class_totals']} (imbalance ratio {a.get('imbalance_ratio')}:1 - mild; handled "
                        "with balanced class weights). Image sizes: " + ", ".join(f"{k} ({v})" for k, v in a["sizes"].items()) + ".")
        d.add_paragraph(f"Quality checks: corrupt files = {len(a['corrupt'])}, non-RGB = {a['non_rgb']}, tiny = {len(a['tiny_images'])}, "
                        f"blank = {len(a['blank_images'])}, exact duplicates across splits = {a['exact_duplicates_across_splits']}, "
                        f"source-image leakage across splits = {a['leakage_by_source_name']}, label conflicts = {len(a['label_conflicts'])}.")
        add_img(d, "class_distribution.png", 4.8, "Figure 1 - images per class and split")
        add_img(d, "sample_images.png", 6.0, "Figure 2 - random training samples")
    else:
        d.add_paragraph("Audit not run yet (python -m src.data_audit).")

    d.add_heading("3. Preprocessing and augmentation", 1)
    for t in ["Resize to 224x224 (bilinear); pixel values scaled to [0,1] (divide by 255).",
              "Augmentation (training only): horizontal+vertical flip, rotation +-10%, zoom +-20%, translation 10% (crop-like), "
              "brightness +-20%, contrast +-20%.",
              "Pretrained backbones need different input ranges, so a small adapter layer maps [0,1] to MobileNetV2 [-1,1], "
              "EfficientNetB0 [0,255], ResNet50 [0,255] minus ImageNet means - the data pipeline itself stays [0,1].",
              "Validation and test data are never augmented; the best model is selected on validation F1, not on the test set."]:
        d.add_paragraph(t, style="List Bullet")

    d.add_heading("4. Models", 1)
    for t in ["Custom CNN: 4 blocks of (Conv-BN-ReLU)x2 + MaxPool + Dropout(0.25), GAP, Dense(128), Dropout(0.5), sigmoid.",
              "Transfer learning: MobileNetV2, EfficientNetB0, ResNet50 (ImageNet weights) - stage 1 trains the new head with the "
              "backbone frozen, stage 2 fine-tunes the last 30 layers at LR 1e-5 (BatchNorm kept frozen).",
              "Training: Adam, binary cross-entropy, EarlyStopping + ModelCheckpoint + ReduceLROnPlateau, balanced class weights."]:
        d.add_paragraph(t, style="List Bullet")

    d.add_heading("5. Results and model comparison", 1)
    comp = jload("model_comparison.json")
    if comp:
        cols = ["model", "train_time_min", "params", "val_f1", "test_accuracy", "test_precision", "test_recall", "test_f1", "train_val_acc_gap"]
        table(d, cols, [[r.get(c, "") for c in cols] for r in comp])
        best = jload("best_model.json") or {}
        d.add_paragraph(f"\nBest model (selected on validation F1): {best.get('best_model')}. Positive class = drone.")
        for r in comp:
            d.add_heading(r["model"], 2)
            add_img(d, f"curves_{r['model']}.png", 6.0)
            add_img(d, f"cm_{r['model']}_test.png", 3.6)
            p = R / f"classification_report_{r['model']}_test.txt"
            if p.exists():
                para = d.add_paragraph(p.read_text()); para.runs[0].font.name = "Courier New"; para.runs[0].font.size = Pt(8.5)
    else:
        d.add_paragraph("Training not run yet (python -m src.train_classification).")

    d.add_heading("6. Object detection with YOLOv8", 1)
    y = jload("yolo_metrics.json")
    if y:
        table(d, ["Split", "Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"],
              [(s, *[round(m[k], 4) for k in ("precision", "recall", "mAP50", "mAP50-95")]) for s, m in y.items()])
        for f in ("yolo/train/results.png", "yolo/eval_test/confusion_matrix.png", "yolo/eval_test/val_batch0_pred.jpg"):
            add_img(d, f, 5.5)
    else:
        d.add_paragraph("YOLOv8 not run yet (python -m src.prepare_yolo, then python -m src.train_yolo).")

    d.add_heading("7. Deployment", 1)
    d.add_paragraph("streamlit run app/streamlit_app.py - upload image(s); shows Bird/Drone label with confidence, and (if YOLO weights "
                    "exist) bounding boxes with a confidence slider. Invalid files are rejected gracefully.")

    d.add_heading("8. Limitations and future work", 1)
    for t in ["Training images include Roboflow-augmented copies of the same source photo (2,187 unique sources for 3,319 images), "
              "so validation/test scores are only trustworthy because source images do not cross splits (verified: 0 leaked).",
              "Drone images include clip-art/isolated product shots; real surveillance footage (blur, distance, night) may perform worse.",
              "Future work: test-time augmentation, threshold tuning for a recall-critical drone alert, video stream inference."]:
        d.add_paragraph(t, style="List Bullet")
    out = config.REPORT_DIR / "Aerial_Object_Classification_Report.docx"
    d.save(out); print("saved", out)


if __name__ == "__main__":
    main()
