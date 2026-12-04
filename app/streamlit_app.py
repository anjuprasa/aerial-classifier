"""Streamlit dashboard.   Run from the project root:   streamlit run app/streamlit_app.py
Tabs: Predict | Dataset | Model performance.  The last two just read files in results/ (committed to GitHub),
so they work on Streamlit Cloud even without TensorFlow being used."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # make `config` and `src` importable

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

import config

R = config.RESULTS_DIR
st.set_page_config(page_title="Aerial Object Dashboard", page_icon="🛩️", layout="wide")


def jload(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def show_img(name, caption=None):
    p = R / name
    if p.exists():
        st.image(str(p), caption=caption)
    else:
        st.caption(f"({name} not found - run the pipeline to generate it)")


@st.cache_resource(show_spinner="Loading classifier ...")
def get_classifier():
    from src.predict import load_classifier
    return load_classifier()


@st.cache_resource(show_spinner="Loading YOLOv8 ...")
def get_detector():
    from src.predict import load_detector
    return load_detector()


st.title("🛩️ Aerial Object Classification & Detection")
st.caption("Bird vs Drone - Custom CNN, transfer learning and YOLOv8")
tab_pred, tab_data, tab_perf = st.tabs(["🔍 Predict", "📊 Dataset", "🏆 Model performance"])

# ------------------------------------------------------------------ Predict
with tab_pred:
    has_cls, has_yolo = config.BEST_MODEL_PATH.exists(), config.YOLO_BEST_WEIGHTS.exists()
    options = [m for m, ok in (("Classification (Bird / Drone)", has_cls), ("Object detection (YOLOv8)", has_yolo)) if ok]
    if not options:
        st.info("No trained model found yet. Train with `python -m src.train_classification` "
                "(optionally `python -m src.train_yolo`).")
    else:
        mode = st.radio("Mode", options, horizontal=True)
        conf_thr = st.slider("YOLO confidence threshold", 0.05, 0.95, 0.25, 0.05) if "detection" in mode else None
        files = st.file_uploader("Upload image(s)", type=["jpg", "jpeg", "png", "bmp", "webp"],
                                 accept_multiple_files=True)
        for f in files or []:
            try:
                img = Image.open(f)
                img.load()
            except (UnidentifiedImageError, OSError):
                st.error(f"'{f.name}' is not a valid image - skipped.")
                continue
            st.subheader(f.name)
            if mode.startswith("Classification"):
                from src.predict import classify
                label, conf, probs = classify(get_classifier(), img)
                c1, c2 = st.columns(2)
                c1.image(img)
                c2.metric("Prediction", label.upper(), f"{conf * 100:.1f}% confidence")
                for k, v in probs.items():
                    c2.progress(float(v), text=f"{k}: {v * 100:.1f}%")
                if conf < 0.7:
                    c2.warning("Low confidence - treat this result with caution.")
            else:
                from src.predict import detect
                annotated, dets = detect(get_detector(), img, conf_thr)
                st.image(annotated, caption=f"{len(dets)} object(s) detected")
                if dets:
                    st.dataframe([{"label": d["label"], "confidence": round(d["confidence"], 3),
                                   "box (x1,y1,x2,y2)": [round(v) for v in d["box_xyxy"]]} for d in dets])
                else:
                    st.info("Nothing detected - try lowering the confidence threshold.")

# ------------------------------------------------------------------ Dataset
with tab_data:
    a = jload("data_audit.json")
    if not a:
        st.info("Run `python -m src.data_audit` to generate the dataset summary.")
    else:
        total = sum(sum(c.values()) for c in a["counts"].values())
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total images", f"{total:,}")
        for col, cls in zip((k2, k3), config.CLASS_NAMES):
            col.metric(f"{cls.title()} images", f"{a['class_totals'].get(cls, 0):,}")
        k4.metric("Imbalance ratio", f"{a.get('imbalance_ratio', 'n/a')} : 1")
        left, right = st.columns(2)
        with left:
            st.subheader("Images per split")
            df = pd.DataFrame(a["counts"]).T
            df["total"] = df.sum(axis=1)
            st.dataframe(df)
            st.subheader("Quality checks")
            st.table(pd.DataFrame({"check": ["Corrupt files", "Non-RGB images", "Tiny images", "Blank images",
                                             "Duplicates across splits", "Source-image leakage", "Label conflicts"],
                                   "found": [len(a["corrupt"]), a["non_rgb"], len(a["tiny_images"]),
                                             len(a["blank_images"]), a["exact_duplicates_across_splits"],
                                             a["leakage_by_source_name"], len(a["label_conflicts"])]}))
            st.caption("Image sizes: " + ", ".join(f"{k} ({v})" for k, v in a["sizes"].items()))
        with right:
            show_img("class_distribution.png")
        st.subheader("Sample images")
        show_img("sample_images.png")

# ------------------------------------------------------------------ Model performance
with tab_perf:
    comp = R / "model_comparison.csv"
    if not comp.exists():
        st.info("Run `python -m src.train_classification` to generate the model comparison.")
    else:
        df = pd.read_csv(comp)
        best = (jload("best_model.json") or {}).get("best_model")
        if best:
            st.success(f"Best model (selected on validation F1): **{best}**")
        st.subheader("Model comparison")
        st.dataframe(df, hide_index=True)
        metric_cols = [c for c in ("test_accuracy", "test_precision", "test_recall", "test_f1") if c in df.columns]
        if metric_cols:
            st.bar_chart(df.set_index("model")[metric_cols])
        st.subheader("Per-model details")
        name = st.selectbox("Model", df["model"].tolist(),
                            index=df["model"].tolist().index(best) if best in df["model"].tolist() else 0)
        c1, c2 = st.columns(2)
        with c1:
            show_img(f"curves_{name}.png", "Training curves")
        with c2:
            show_img(f"cm_{name}_test.png", "Confusion matrix (test set)")
        rp = R / f"classification_report_{name}_test.txt"
        if rp.exists():
            st.code(rp.read_text())

    y = jload("yolo_metrics.json")
    if y:
        st.subheader("YOLOv8 detection metrics")
        st.dataframe(pd.DataFrame({s: {k: round(v, 4) for k, v in m.items() if not isinstance(v, list)}
                                   for s, m in y.items()}).T)
        show_img("yolo/train/results.png", "YOLOv8 training results")
