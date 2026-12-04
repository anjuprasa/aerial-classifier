"""STEP 2 - audit the classification dataset (counts, imbalance, corrupt images, duplicates, leakage).
    python -m src.data_audit            # report only
    python -m src.data_audit --fix      # also quarantines corrupt/tiny/blank images (moved, never deleted)
Outputs: results/data_audit.json, results/class_distribution.png, results/sample_images.png"""
import argparse
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import config
from src.utils import audit_classification_dataset, list_images, save_json


def plot_distribution(counts, path):
    splits = list(counts)
    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.35
    for i, cls in enumerate(config.CLASS_NAMES):
        ax.bar([x + i * w for x in range(len(splits))], [counts[s].get(cls, 0) for s in splits], w, label=cls)
    ax.set_xticks([x + w / 2 for x in range(len(splits))], splits)
    ax.set_ylabel("images"); ax.set_title("Images per class / split"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_samples(path, n=6):
    random.seed(config.SEED)
    fig, axes = plt.subplots(len(config.CLASS_NAMES), n, figsize=(2.2 * n, 2.4 * len(config.CLASS_NAMES)))
    for r, cls in enumerate(config.CLASS_NAMES):
        files = list_images(config.CLS_DATA_DIR / "train" / cls)
        for c, f in enumerate(random.sample(files, min(n, len(files)))):
            axes[r][c].imshow(Image.open(f).convert("RGB")); axes[r][c].axis("off")
            if c == 0:
                axes[r][c].set_title(cls, loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--fix", action="store_true")
    rep = audit_classification_dataset(config.CLS_DATA_DIR, config.CLASS_NAMES, fix=ap.parse_args().fix)
    save_json(rep, config.RESULTS_DIR / "data_audit.json")
    plot_distribution(rep["counts"], config.RESULTS_DIR / "class_distribution.png")
    plot_samples(config.RESULTS_DIR / "sample_images.png")
    print({k: v for k, v in rep.items() if k not in ("corrupt", "tiny_images", "blank_images", "label_conflicts")})
    for k in ("corrupt", "tiny_images", "blank_images", "label_conflicts"):
        print(f"{k}: {len(rep[k])}")
