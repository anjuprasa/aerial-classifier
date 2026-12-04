"""Train + compare Custom CNN and transfer-learning models, then save the best for Streamlit.

    python -m src.train_classification                       # everything (custom + 3 backbones)
    python -m src.train_classification --models custom MobileNetV2
    python -m src.train_classification --quick               # 1 epoch smoke test (check the pipeline works)

The best model is chosen on VALIDATION F1 (never on the test set) and copied to models/best_model.keras.
Outputs: results/model_comparison.csv|json, curves_*.png, cm_*.png, classification_report_*.txt"""
import argparse
import json
import shutil
import time

import numpy as np
import pandas as pd
import tensorflow as tf

import config
from src.data_loader import make_dataset
from src.evaluate import evaluate_model, plot_history
from src.models import build_model, unfreeze_backbone
from src.utils import compute_class_weights, save_json


def compile_model(model, lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.Precision(name="precision"),
                           tf.keras.metrics.Recall(name="recall"), tf.keras.metrics.AUC(name="auc")])


def callbacks(ckpt_path, patience=5):
    return [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
            tf.keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_loss", save_best_only=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7)]


def merge(h1, h2):
    return {k: list(h1.get(k, [])) + list(h2.get(k, [])) for k in set(h1) | set(h2)}


def train_one(name, train_ds, val_ds, cw, quick):
    ckpt = config.MODELS_DIR / f"{name}.keras"
    model, base = build_model(name)
    t0 = time.time()
    if base is None:                                    # custom CNN
        compile_model(model, config.LR_CUSTOM)
        hist = model.fit(train_ds, validation_data=val_ds, epochs=1 if quick else config.EPOCHS_CUSTOM,
                         class_weight=cw, callbacks=callbacks(ckpt, patience=7)).history
    else:                                               # transfer learning: head first, then fine-tune
        compile_model(model, config.LR_HEAD)
        h1 = model.fit(train_ds, validation_data=val_ds, epochs=1 if quick else config.EPOCHS_TRANSFER_HEAD,
                       class_weight=cw, callbacks=callbacks(ckpt)).history
        unfreeze_backbone(base)
        compile_model(model, config.LR_FINE)            # MUST recompile after changing trainable flags
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=1 if quick else config.EPOCHS_TRANSFER_FINE,
                       class_weight=cw, callbacks=callbacks(ckpt)).history
        hist = merge(h1, h2)
    train_time = time.time() - t0
    best = tf.keras.models.load_model(ckpt)             # best checkpoint (lowest val_loss)
    plot_history(hist, name)
    return best, hist, train_time


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["custom"] + config.TRANSFER_BACKBONES)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    tf.keras.utils.set_random_seed(config.SEED)

    train_ds, val_ds, test_ds = (make_dataset("train", shuffle=True), make_dataset("valid"), make_dataset("test"))
    train_counts = {c: len(list((config.CLS_DATA_DIR / "train" / c).glob("*"))) for c in config.CLASS_NAMES}
    cw = compute_class_weights(train_counts, config.CLASS_NAMES)
    print("class weights:", cw)

    rows = []
    for name in args.models:
        print(f"\n===== {name} =====")
        model, hist, secs = train_one(name, train_ds, val_ds, cw, args.quick)
        val_m, _ = evaluate_model(model, val_ds, name, "valid")
        test_m, rep = evaluate_model(model, test_ds, name, "test")
        print(rep)
        gap = float(np.max(hist["accuracy"]) - np.max(hist["val_accuracy"])) if "val_accuracy" in hist else np.nan
        rows.append({"model": name, "train_time_min": round(secs / 60, 2), "params": int(model.count_params()),
                     "epochs_run": len(hist["loss"]), "train_val_acc_gap": round(gap, 4),
                     **{f"val_{k}": round(v, 4) for k, v in val_m.items() if k != "confusion_matrix"},
                     **{f"test_{k}": round(v, 4) for k, v in test_m.items() if k != "confusion_matrix"}})
        save_json({"history": hist, "test_confusion_matrix": test_m["confusion_matrix"]},
                  config.RESULTS_DIR / f"history_{name}.json")

    df = pd.DataFrame(rows).sort_values("val_f1", ascending=False)
    df.to_csv(config.RESULTS_DIR / "model_comparison.csv", index=False)
    save_json(df.to_dict("records"), config.RESULTS_DIR / "model_comparison.json")
    best_name = df.iloc[0]["model"]
    shutil.copy(config.MODELS_DIR / f"{best_name}.keras", config.BEST_MODEL_PATH)
    config.CLASS_NAMES_PATH.write_text(json.dumps(config.CLASS_NAMES))
    save_json({"best_model": best_name, "selected_by": "validation F1"}, config.RESULTS_DIR / "best_model.json")
    print("\n", df.to_string(index=False), f"\n\nBest model: {best_name} -> {config.BEST_MODEL_PATH}")
