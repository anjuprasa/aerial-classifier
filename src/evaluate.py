"""Evaluation: accuracy, precision, recall, F1, confusion matrix, classification report, curves.
Standalone:  python -m src.evaluate --model models/best_model.keras --split test"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

import config
from src.utils import save_json


def predict_dataset(model, ds):
    y_true = np.concatenate([y.numpy().ravel() for _, y in ds]).astype(int)   # ds must be unshuffled
    y_prob = model.predict(ds, verbose=0).ravel()
    return y_true, y_prob


def compute_metrics(y_true, y_prob, thr=0.5):
    y_pred = (y_prob >= thr).astype(int)
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),   # positive class = drone
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else float("nan")}


def evaluate_model(model, ds, name: str, split: str = "test"):
    y_true, y_prob = predict_dataset(model, ds)
    m = compute_metrics(y_true, y_prob)
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=config.CLASS_NAMES,
                yticklabels=config.CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"{name} - {split}")
    fig.tight_layout(); fig.savefig(config.RESULTS_DIR / f"cm_{name}_{split}.png", dpi=150); plt.close(fig)
    rep = classification_report(y_true, y_pred, target_names=config.CLASS_NAMES, digits=4)
    (config.RESULTS_DIR / f"classification_report_{name}_{split}.txt").write_text(rep)
    m["confusion_matrix"] = cm.tolist()
    return m, rep


def plot_history(history: dict, name: str):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, title in zip(axes, ("accuracy", "loss"), ("Accuracy", "Loss")):
        ax.plot(history.get(key, []), label="train")
        ax.plot(history.get(f"val_{key}", []), label="validation")
        ax.set_title(f"{name} - {title}"); ax.set_xlabel("epoch"); ax.legend()
    fig.tight_layout(); fig.savefig(config.RESULTS_DIR / f"curves_{name}.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    import tensorflow as tf
    from src.data_loader import make_dataset
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.BEST_MODEL_PATH)); ap.add_argument("--split", default="test")
    a = ap.parse_args()
    mdl = tf.keras.models.load_model(a.model)
    metrics, report = evaluate_model(mdl, make_dataset(a.split), "standalone", a.split)
    print(report); save_json(metrics, config.RESULTS_DIR / f"standalone_{a.split}_metrics.json")
