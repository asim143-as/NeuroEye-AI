"""Download and prepare real medical image datasets from Hugging Face Hub.

Datasets:
1. Retina / Eye Diseases: nks9/NKS_EYE_DISEASE_CLASSIFICATION
   Classes: cataract, diabetic_retinopathy, glaucoma, normal (4,217 real fundus images)
2. Brain Tumor MRI: Hemg/Brain-Tumor-MRI-Dataset
   Classes: glioma, meningioma, notumor, pituitary (7,023 real MRI images)

Output layout (ImageFolder-ready, JPEG resized to max side 320px for fast training):
  data/retina/{train,val,test}/<class_name>/*.jpg
  data/brain/{train,val,test}/<class_name>/*.jpg
Plus 1 held-out test sample per class copied into:
  static/samples/retina/<class_name>.jpg
  static/samples/brain/<class_name>.jpg
"""
import io
import json
import os
import shutil
import time
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
import requests
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
TMP_DIR = os.path.join(DATA_DIR, "_downloads")
SAMPLES_DIR = os.path.join(ROOT, "static", "samples")

RETINA_CLASSES = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]
BRAIN_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

MAX_SIDE = 320
JPEG_QUALITY = 92


def _download_hf_file(repo, filename):
    """Stream-download a dataset file directly from HF Hub resolve URL with progress."""
    os.makedirs(TMP_DIR, exist_ok=True)
    safe_name = repo.replace("/", "__") + "__" + filename.replace("/", "__")
    dest = os.path.join(TMP_DIR, safe_name)
    if os.path.exists(dest) and os.path.getsize(dest) > 1024 * 1024:
        print(f"  [Cache] Using {safe_name} ({os.path.getsize(dest)/1e6:.1f} MB)")
        return dest

    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{filename}"
    part = dest + ".part"
    print(f"  [DL] {url}")
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        t0 = time.time()
        last_print = t0
        with open(part, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
                now = time.time()
                if now - last_print >= 5.0 or (total and done >= total):
                    elapsed = max(now - t0, 1e-6)
                    speed = (done / (1024 * 1024)) / elapsed
                    pct = f"{done * 100 / total:5.1f}%" if total else "?%"
                    print(f"    {done/(1024*1024):6.1f} / {total/(1024*1024):6.1f} MB ({pct}) @ {speed:.2f} MB/s", flush=True)
                    last_print = now
    os.replace(part, dest)
    return dest


def _save_pil(img_bytes, out_path):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    w, h = img.size
    scale = MAX_SIDE / max(w, h)
    if scale < 1.0:
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path, "JPEG", quality=JPEG_QUALITY)


def _extract_image_bytes(val):
    if isinstance(val, dict):
        if val.get("bytes") is not None:
            return val["bytes"]
        if val.get("path") and os.path.exists(val["path"]):
            with open(val["path"], "rb") as f:
                return f.read()
    elif isinstance(val, (bytes, bytearray)):
        return bytes(val)
    raise ValueError(f"Unsupported image cell type: {type(val)}")


def _stratified_split(items_by_class, val_ratio=0.15, test_ratio=0.15, seed=42):
    rng = np.random.default_rng(seed)
    splits = {"train": [], "val": [], "test": []}
    for cls_name, items in sorted(items_by_class.items()):
        idx = rng.permutation(len(items))
        n = len(items)
        n_test = max(1, int(round(n * test_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        for pos in idx[:n_test]:
            splits["test"].append((cls_name, items[pos]))
        for pos in idx[n_test:n_test + n_val]:
            splits["val"].append((cls_name, items[pos]))
        for pos in idx[n_test + n_val:]:
            splits["train"].append((cls_name, items[pos]))
    return splits


def prepare_retina():
    out_root = os.path.join(DATA_DIR, "retina")
    meta_path = os.path.join(out_root, "meta.json")
    if os.path.exists(meta_path):
        print("[Retina] Already prepared:", out_root)
        return

    print("[Retina] Downloading nks9/NKS_EYE_DISEASE_CLASSIFICATION from Hugging Face...", flush=True)
    repo = "nks9/NKS_EYE_DISEASE_CLASSIFICATION"
    train_files = [
        _download_hf_file(repo, "data/train-00000-of-00002.parquet"),
        _download_hf_file(repo, "data/train-00001-of-00002.parquet"),
    ]
    test_file = _download_hf_file(repo, "data/test-00000-of-00001.parquet")

    if os.path.exists(out_root):
        shutil.rmtree(out_root)

    print("[Retina] Extracting train/val images...", flush=True)
    train_by_cls = defaultdict(list)
    idx_counter = 0
    for pf in train_files:
        table = pq.read_table(pf, columns=["image", "label"])
        images = table.column("image").to_pylist()
        labels = table.column("label").to_pylist()
        for img_cell, lbl in zip(images, labels):
            cls_name = RETINA_CLASSES[int(lbl)]
            train_by_cls[cls_name].append((idx_counter, _extract_image_bytes(img_cell)))
            idx_counter += 1

    rng = np.random.default_rng(42)
    counts = {"train": {}, "val": {}, "test": {}}
    for cls_name, items in sorted(train_by_cls.items()):
        perm = rng.permutation(len(items))
        n_val = max(1, int(round(len(items) * 0.15)))
        val_idx = set(perm[:n_val].tolist())
        counts["train"][cls_name] = 0
        counts["val"][cls_name] = 0
        for pos, (gid, raw) in enumerate(items):
            split = "val" if pos in val_idx else "train"
            out_path = os.path.join(out_root, split, cls_name, f"retina_{gid:05d}.jpg")
            _save_pil(raw, out_path)
            counts[split][cls_name] += 1

    print("[Retina] Extracting test images...", flush=True)
    table = pq.read_table(test_file, columns=["image", "label"])
    images = table.column("image").to_pylist()
    labels = table.column("label").to_pylist()
    sample_saved = set()
    sample_dir = os.path.join(SAMPLES_DIR, "retina")
    os.makedirs(sample_dir, exist_ok=True)
    for i, (img_cell, lbl) in enumerate(zip(images, labels)):
        cls_name = RETINA_CLASSES[int(lbl)]
        raw = _extract_image_bytes(img_cell)
        out_path = os.path.join(out_root, "test", cls_name, f"retina_test_{i:05d}.jpg")
        _save_pil(raw, out_path)
        counts["test"][cls_name] = counts["test"].get(cls_name, 0) + 1
        if cls_name not in sample_saved:
            shutil.copy2(out_path, os.path.join(sample_dir, f"{cls_name}.jpg"))
            sample_saved.add(cls_name)

    with open(meta_path, "w") as f:
        json.dump({"repo": repo, "classes": RETINA_CLASSES, "counts": counts}, f, indent=2)
    print("[Retina] Done!", json.dumps(counts, indent=2), flush=True)
    for pf in train_files + [test_file]:
        if os.path.exists(pf):
            os.remove(pf)


def prepare_brain():
    out_root = os.path.join(DATA_DIR, "brain")
    meta_path = os.path.join(out_root, "meta.json")
    if os.path.exists(meta_path):
        print("[Brain] Already prepared:", out_root)
        return

    print("[Brain] Downloading Hemg/Brain-Tumor-MRI-Dataset from Hugging Face...", flush=True)
    repo = "Hemg/Brain-Tumor-MRI-Dataset"
    pf = _download_hf_file(repo, "data/train-00000-of-00001.parquet")

    if os.path.exists(out_root):
        shutil.rmtree(out_root)

    print("[Brain] Reading parquet and doing stratified 70/15/15 split...", flush=True)
    table = pq.read_table(pf, columns=["image", "label"])
    images = table.column("image").to_pylist()
    labels = table.column("label").to_pylist()

    by_cls = defaultdict(list)
    for i, (img_cell, lbl) in enumerate(zip(images, labels)):
        cls_name = BRAIN_CLASSES[int(lbl)]
        by_cls[cls_name].append((i, _extract_image_bytes(img_cell)))

    splits = _stratified_split(by_cls, val_ratio=0.15, test_ratio=0.15, seed=42)
    counts = {"train": {}, "val": {}, "test": {}}
    sample_saved = set()
    sample_dir = os.path.join(SAMPLES_DIR, "brain")
    os.makedirs(sample_dir, exist_ok=True)

    for split_name, entries in splits.items():
        for cls_name, (gid, raw) in entries:
            out_path = os.path.join(out_root, split_name, cls_name, f"brain_{gid:05d}.jpg")
            _save_pil(raw, out_path)
            counts[split_name][cls_name] = counts[split_name].get(cls_name, 0) + 1
            if split_name == "test" and cls_name not in sample_saved:
                shutil.copy2(out_path, os.path.join(sample_dir, f"{cls_name}.jpg"))
                sample_saved.add(cls_name)

    with open(meta_path, "w") as f:
        json.dump({"repo": repo, "classes": BRAIN_CLASSES, "counts": counts}, f, indent=2)
    print("[Brain] Done!", json.dumps(counts, indent=2), flush=True)
    if os.path.exists(pf):
        os.remove(pf)


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    prepare_brain()
    prepare_retina()
    if os.path.isdir(TMP_DIR) and not os.listdir(TMP_DIR):
        os.rmdir(TMP_DIR)
    print("\nALL DATASETS PREPARED SUCCESSFULLY.", flush=True)
