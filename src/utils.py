"""TensorFlow-free helpers: dataset auditing, label validation, data preparation.
Kept separate so they can be tested without installing TensorFlow."""
import hashlib
import json
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ------------------------------------------------------------------ data preparation
def unzip_datasets(zip_dir: Path, out_dir: Path) -> None:
    """Extract train/valid/test zips (any '*train*.zip' naming) into out_dir/{train,valid,test}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        zips = sorted(Path(zip_dir).glob(f"{split}*.zip"))
        if not zips:
            print(f"[warn] no zip for split '{split}' in {zip_dir}")
            continue
        for z in zips:
            print(f"extracting {z.name} ...")
            with zipfile.ZipFile(z) as zf:
                zf.extractall(out_dir)


def list_images(split_dir: Path):
    return [p for p in Path(split_dir).rglob("*") if p.suffix.lower() in IMG_EXTS]


# ------------------------------------------------------------------ audit
def audit_classification_dataset(data_dir: Path, class_names, fix: bool = False, quarantine_dir: Path = None):
    """Inspect dataset: counts, corrupt files, odd modes, sizes, duplicates, leakage.
    fix=True MOVES corrupt / tiny / blank files to a quarantine folder (never deletes)."""
    data_dir = Path(data_dir)
    report = {"counts": {}, "corrupt": [], "non_rgb": 0, "sizes": {}, "exact_duplicates_within_split": 0,
              "exact_duplicates_across_splits": 0, "label_conflicts": [], "leakage_by_source_name": 0,
              "tiny_images": [], "blank_images": []}
    md5_map = defaultdict(list)
    sizes = Counter()
    src_splits = defaultdict(set)
    for split in ("train", "valid", "test"):
        for cls in class_names:
            folder = data_dir / split / cls
            files = list_images(folder) if folder.exists() else []
            report["counts"].setdefault(split, {})[cls] = len(files)
            for p in files:
                try:
                    with Image.open(p) as im:
                        im.verify()
                    with Image.open(p) as im:
                        if im.mode != "RGB":
                            report["non_rgb"] += 1
                        rgb = im.convert("RGB")
                        sizes[rgb.size] += 1
                        if min(rgb.size) < 32:
                            report["tiny_images"].append(str(p))
                        if np.asarray(rgb.resize((16, 16))).std() < 3:
                            report["blank_images"].append(str(p))
                except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as e:
                    report["corrupt"].append({"file": str(p), "error": str(e)})
                    continue
                md5_map[hashlib.md5(p.read_bytes()).hexdigest()].append((split, cls, p))
                src_splits[p.name.split(".rf.")[0]].add(split)
    report["sizes"] = {f"{w}x{h}": n for (w, h), n in sizes.most_common(10)}
    for group in md5_map.values():
        if len(group) > 1:
            if len({g[0] for g in group}) > 1:
                report["exact_duplicates_across_splits"] += 1
            else:
                report["exact_duplicates_within_split"] += 1
            if len({g[1] for g in group}) > 1:
                report["label_conflicts"].append([str(g[2]) for g in group])
    report["leakage_by_source_name"] = sum(1 for s in src_splits.values() if len(s) > 1)
    tot = Counter()
    for split in report["counts"].values():
        for cls, n in split.items():
            tot[cls] += n
    report["class_totals"] = dict(tot)
    if tot and min(tot.values()) > 0:
        report["imbalance_ratio"] = round(max(tot.values()) / min(tot.values()), 3)
    if fix:
        q = Path(quarantine_dir or data_dir / "_quarantine")
        q.mkdir(parents=True, exist_ok=True)
        bad = [c["file"] for c in report["corrupt"]] + report["tiny_images"] + report["blank_images"]
        for f in bad:
            shutil.move(f, q / Path(f).name)
        report["quarantined"] = len(bad)
    return report


def compute_class_weights(counts: dict, class_names):
    """Balanced class weights: total / (n_classes * count_c). Keys are class indices."""
    total = sum(counts[c] for c in class_names)
    return {i: total / (len(class_names) * counts[c]) for i, c in enumerate(class_names)}


# ------------------------------------------------------------------ YOLO labels
def validate_yolo_dataset(root: Path, n_classes: int, fix: bool = False):
    """Validate YOLO txt labels. Expects root/{train,valid,test}/{images,labels}.
    Reports images without labels, labels without images, malformed lines, out-of-range
    coordinates, unknown class ids and the class histogram. fix=True rewrites label files
    in place: clips coordinates to [0,1] and drops malformed / degenerate lines."""
    root = Path(root)
    out = {"splits": {}, "class_hist": Counter(), "problems": []}
    for split in ("train", "valid", "test"):
        img_dir, lbl_dir = root / split / "images", root / split / "labels"
        if not img_dir.exists():
            continue
        imgs = {p.stem: p for p in list_images(img_dir)}
        lbls = {p.stem: p for p in lbl_dir.glob("*.txt")} if lbl_dir.exists() else {}
        info = {"images": len(imgs), "labels": len(lbls),
                "images_without_label": sorted(set(imgs) - set(lbls))[:20],
                "labels_without_image": sorted(set(lbls) - set(imgs))[:20],
                "empty_labels": 0, "boxes": 0, "fixed_files": 0}
        for stem, lp in lbls.items():
            clean, changed = [], False
            for ln, line in enumerate(lp.read_text().splitlines(), 1):
                parts = line.split()
                if not parts:
                    continue
                try:
                    if len(parts) != 5:
                        raise ValueError("expected 5 values; polygon/segmentation labels are not supported")
                    cid = int(float(parts[0]))
                    vals = [float(x) for x in parts[1:5]]
                except ValueError as e:
                    out["problems"].append(f"{split}/{lp.name}:{ln} malformed ({e})")
                    changed = True
                    continue
                if not (0 <= cid < n_classes):
                    out["problems"].append(f"{split}/{lp.name}:{ln} class id {cid} outside 0..{n_classes - 1}")
                    changed = True
                    continue
                x, y, w, h = vals
                eps = 1e-6
                outside = (x - w / 2 < -eps) or (y - h / 2 < -eps) or (x + w / 2 > 1 + eps) or (y + h / 2 > 1 + eps)
                if not all(0 <= v <= 1 for v in vals) or w <= 0 or h <= 0 or outside:
                    out["problems"].append(f"{split}/{lp.name}:{ln} bad coords {vals}")
                    x1, y1 = max(0.0, x - w / 2), max(0.0, y - h / 2)
                    x2, y2 = min(1.0, x + w / 2), min(1.0, y + h / 2)
                    w, h = x2 - x1, y2 - y1
                    changed = True
                    if w <= 0 or h <= 0:
                        continue
                    x, y = x1 + w / 2, y1 + h / 2
                clean.append(f"{cid} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
                out["class_hist"][cid] += 1
                info["boxes"] += 1
            if not clean:
                info["empty_labels"] += 1
            if changed and fix:
                lp.write_text("\n".join(clean) + ("\n" if clean else ""))
                info["fixed_files"] += 1
        out["splits"][split] = info
    out["class_hist"] = dict(out["class_hist"])
    return out


def write_yolo_yaml(root: Path, class_names, yaml_path: Path):
    root = Path(root).resolve()
    lines = [f"path: {root.as_posix()}", "train: train/images", "val: valid/images", "test: test/images",
             f"nc: {len(class_names)}", "names:"]
    lines += [f"  {i}: {n}" for i, n in enumerate(class_names)]
    Path(yaml_path).write_text("\n".join(lines) + "\n")
    return yaml_path


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
