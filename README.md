# Aerial Object Classification & Detection (Bird vs Drone)

Custom CNN + transfer learning (MobileNetV2 / EfficientNetB0 / ResNet50) + YOLOv8, deployed with Streamlit.

```
config.py                 all paths / hyper-parameters in one place
src/prepare_data.py       unzip train/valid/test zips -> data/classification/
src/data_audit.py         dataset audit (counts, corrupt, duplicates, leakage) + plots   [--fix quarantines bad files]
src/data_loader.py        224x224 resize, [0,1] normalisation, augmentation layers
src/models.py             custom CNN + transfer models
src/train_classification.py  train + compare + pick best (on validation F1) -> models/best_model.keras
src/evaluate.py           confusion matrix, classification report, curves
src/prepare_yolo.py       validate YOLO labels (+ --fix), write data.yaml
src/train_yolo.py         YOLOv8 train / validate / predict -> models/yolov8_best.pt
src/predict.py            inference helpers (used by app + tests)
src/make_report.py        builds report/*.docx from REAL results
app/streamlit_app.py      web UI
notebooks/aerial_classification.ipynb
tests/                    pytest suite
```

## Setup (VS Code)
```bash
python -m venv .venv                # Python 3.10-3.12
.venv\Scripts\activate              # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```
In VS Code: Ctrl+Shift+P -> "Python: Select Interpreter" -> pick `.venv`. Open the notebook and select the same kernel.

## Run order
```bash
python -m src.prepare_data --zip_dir <folder containing the 3 zips>   # 1. extract
python -m src.data_audit                                              # 2. audit (add --fix if it reports bad files)
python -m src.train_classification --quick                            # 3. 1-epoch smoke test (minutes)
python -m src.train_classification                                    # 4. full training
python -m src.prepare_yolo && python -m src.train_yolo                # 5. optional detection
pytest -q                                                             # 6. tests
python -m src.make_report                                             # 7. report with real numbers
streamlit run app/streamlit_app.py                                    # 8. app
```

## Manual steps YOU must do
1. **Download the YOLO dataset labels.** The three zips you gave me contain *only images* (3,319 `.jpg`, no `.txt` files). Download the
   object-detection dataset from the Drive link in your brief and arrange it as `data/detection/{train,valid,test}/{images,labels}`.
   (If your download is already Roboflow-style with its own `data.yaml`, keep the folders, just run `prepare_yolo` which rewrites `data.yaml`.)
2. **Verify YOLO class ids**: `config.YOLO_CLASS_NAMES = ["bird","drone"]` is an assumption. Check the histogram printed by
   `prepare_yolo` and open 2-3 labelled images; swap the order in `config.py` if id 0 is actually drone.
3. **Internet on first run**: ImageNet weights (Keras) and `yolov8n.pt` are downloaded automatically once.
4. **Use a GPU if you can** (Google Colab free T4 works: upload the project, `pip install -r requirements.txt`). CPU training of all 4 models +
   YOLO can take many hours; for CPU use `--models custom MobileNetV2` and `--epochs 20` for YOLO.
5. **Re-run `python -m src.make_report`** after training. The report shipped now has real dataset numbers but empty results sections.
6. **Video + GitHub** (brief deliverables): record a screen capture of the Streamlit app; `git init`, commit, push (`.gitignore` already excludes data).
7. **Streamlit Community Cloud** (optional): GitHub file limit is 100 MB, so commit `models/best_model.keras` only if smaller (MobileNetV2 ~ 25 MB OK,
   ResNet50 may exceed -> use Git LFS), and use `tensorflow-cpu` in the cloud requirements.

## What I found in your dataset
3,319 images, all 416x416 RGB, none corrupt/blank/tiny, no duplicates, no label conflicts, **no source image shared across splits**.
Mild imbalance (bird 1,752 vs drone 1,567 = 1.12:1; handled with class weights). Train/valid/test counts match the brief exactly.
Note: 2,187 unique source photos back 3,319 images (Roboflow augmented copies inside the same split) - fine, but the effective train set is smaller than it looks.
