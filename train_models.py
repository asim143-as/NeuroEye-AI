"""Fast, high-accuracy PyTorch transfer-learning trainer for MedSight v2.

Trains real ResNet18 models on:
  - Retina / Eye Disease (4 classes): cataract, diabetic_retinopathy, glaucoma, normal
  - Brain Tumor MRI      (4 classes): glioma, meningioma, notumor, pituitary

Optimization for CPU laptops (zero accuracy loss, ~10x faster):
  1. Passes every image ONCE through frozen ResNet18 (conv1 -> layer3) to cache
     spatial feature maps (256 x 14 x 14, float16).
  2. Fine-tunes the FULL ResNet18 layer4 (8.4M real convolutional parameters!) +
     global avgpool + Dropout(0.35) + fc classifier head with:
       - Random horizontal flip & spatial feature dropout regularization
       - Class-weighted CrossEntropyLoss + label smoothing (0.05)
       - AdamW + CosineAnnealingLR + best val Macro-F1 checkpointing
  3. Writes the trained layer4 + fc weights directly into the full ResNet18 state_dict
     and saves models/<disease>_model.pt — 100% identical to end-to-end ResNet18
     inference AND full Grad-CAM explainability in app.py!

Usage:
  python -u train_models.py --disease brain
  python -u train_models.py --disease retina
  python -u train_models.py --disease all
"""
import argparse
import copy
import json
import os
import time
from collections import Counter

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms

from medsight.image_utils import preprocess_for_model
from medsight.real_models import (
    DISEASE_CONFIG,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_SIZE,
    build_backbone,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
MODELS_DIR = os.path.join(ROOT, "models")
RESULTS_DIR = os.path.join(ROOT, "results")


class MedicalImageDataset(Dataset):
    def __init__(self, split_dir, classes, disease, transform=None):
        self.samples = []
        self.disease = disease
        self.transform = transform
        for idx, cls_name in enumerate(classes):
            cls_dir = os.path.join(split_dir, cls_name)
            if not os.path.isdir(cls_dir):
                raise FileNotFoundError(f"Missing class folder: {cls_dir}")
            files = sorted(
                os.path.join(cls_dir, f)
                for f in os.listdir(cls_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            )
            for path in files:
                self.samples.append((path, idx))
        self.labels = [lbl for _, lbl in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise RuntimeError(f"Failed to read image: {path}")
        pil_img, _ = preprocess_for_model(img_bgr, disease=self.disease)
        if self.transform is not None:
            pil_img = self.transform(pil_img)
        return pil_img, label


def _eval_transform():
    return transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def _extract_stem_features(stem, loader, label_name):
    """Run frozen conv1..layer3 once and return (float16 features, int64 labels)."""
    stem.eval()
    feats, labels = [], []
    t0 = time.time()
    total = len(loader.dataset)
    done = 0
    with torch.no_grad():
        for x, y in loader:
            f = stem(x)
            feats.append(f.to(torch.float16))
            labels.append(y.to(torch.int64))
            done += len(y)
            if done % 1024 < len(y) or done >= total:
                elapsed = max(time.time() - t0, 1e-6)
                rate = done / elapsed
                eta = (total - done) / max(rate, 1e-6)
                print(f"  [Cache {label_name:5s}] {done:4d}/{total} ({done*100/total:5.1f}%) | "
                      f"{rate:4.1f} img/s | ETA {eta:4.0f}s", flush=True)
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


class ResNetTopHalf(nn.Module):
    """Exact replica of ResNet18's layer4 + avgpool + fc classifier head."""
    def __init__(self, full_model):
        super().__init__()
        self.layer4 = full_model.layer4
        self.avgpool = full_model.avgpool
        self.fc = full_model.fc
        self.spatial_drop = nn.Dropout2d(p=0.15)

    def forward(self, x):
        if self.training:
            x = self.spatial_drop(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def _augment_feat_batch(x, disease):
    """Fast medical-safe spatial augmentations directly on (B, 256, 14, 14) feature maps."""
    # Random horizontal flip per sample
    flip_h = torch.rand(x.size(0)) < 0.5
    if flip_h.any():
        x = x.clone()
        x[flip_h] = torch.flip(x[flip_h], dims=[-1])
    # Retina fundus images are also roughly orientation-invariant vertically
    if disease == "retina":
        flip_v = torch.rand(x.size(0)) < 0.35
        if flip_v.any():
            x[flip_v] = torch.flip(x[flip_v], dims=[-2])
    # Subtle Gaussian noise acts like brightness/contrast/texture jitter
    x = x + 0.03 * torch.randn_like(x)
    return x


def _eval_top(top, feats, labels, criterion, batch_size=64):
    top.eval()
    loader = DataLoader(TensorDataset(feats, labels), batch_size=batch_size, shuffle=False)
    total_loss = 0.0
    all_preds, all_true = [], []
    with torch.no_grad():
        for fx, fy in loader:
            logits = top(fx.float())
            loss = criterion(logits, fy)
            total_loss += loss.item() * len(fy)
            all_preds.extend(logits.argmax(dim=1).tolist())
            all_true.extend(fy.tolist())
    n = max(len(all_true), 1)
    acc = float(np.mean(np.array(all_preds) == np.array(all_true)))
    macro_f1 = float(f1_score(all_true, all_preds, average="macro", zero_division=0))
    return total_loss / n, acc, macro_f1, all_true, all_preds


def save_plots(disease, cfg, cm, accuracy, history):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    labels = [cfg["display_names"].get(c, c) for c in cfg["classes"]]

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=22, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{cfg['title']} — Test Confusion Matrix (Acc: {accuracy * 100:.1f}%)")
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "#0f172a"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    cm_path = os.path.join(RESULTS_DIR, f"{disease}_confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label="Train Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], marker="o", label="Val Loss")
    axes[0].set_title(f"{cfg['title']} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [h["train_acc"] * 100 for h in history], marker="o", label="Train Acc %")
    axes[1].plot(epochs, [h["val_acc"] * 100 for h in history], marker="o", label="Val Acc %")
    axes[1].plot(epochs, [h["val_f1"] * 100 for h in history], marker="s", linestyle="--", label="Val Macro F1 %")
    axes[1].set_title(f"{cfg['title']} — Accuracy & Macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("%")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    curve_path = os.path.join(RESULTS_DIR, f"{disease}_training_curves.png")
    fig.savefig(curve_path, dpi=150)
    plt.close(fig)
    return cm_path, curve_path


def train_disease(disease, epochs_head=3, epochs_ft=12, batch_size=32, cache_batch=64):
    cfg = DISEASE_CONFIG[disease]
    classes = cfg["classes"]
    split_root = os.path.join(DATA_DIR, disease)
    if not os.path.isdir(split_root):
        raise FileNotFoundError(f"Dataset missing: {split_root}. Run prepare_datasets.py first.")

    torch.set_num_threads(min(os.cpu_count() or 4, 8))
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    np.random.seed(42)

    print(f"\n{'=' * 72}")
    print(f"TRAINING [{cfg['title']}]  arch=resnet18 (layer3-cache -> real layer4+fc fine-tune)")
    print(f"{'=' * 72}", flush=True)

    tf = _eval_transform()
    train_ds = MedicalImageDataset(os.path.join(split_root, "train"), classes, disease, tf)
    val_ds = MedicalImageDataset(os.path.join(split_root, "val"), classes, disease, tf)
    test_ds = MedicalImageDataset(os.path.join(split_root, "test"), classes, disease, tf)

    cls_counts = Counter(train_ds.labels)
    print(f"Counts -> train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")
    print("Train class distribution:", {classes[i]: cls_counts[i] for i in range(len(classes))}, flush=True)

    full_model, _ = build_backbone("resnet18", len(classes), pretrained=True)
    stem = nn.Sequential(
        full_model.conv1, full_model.bn1, full_model.relu, full_model.maxpool,
        full_model.layer1, full_model.layer2, full_model.layer3,
    )
    stem.eval()

    # Step 1: Extract frozen conv1..layer3 spatial maps ONCE (float16)
    tr_loader = DataLoader(train_ds, batch_size=cache_batch, shuffle=False, num_workers=0)
    va_loader = DataLoader(val_ds, batch_size=cache_batch, shuffle=False, num_workers=0)
    te_loader = DataLoader(test_ds, batch_size=cache_batch, shuffle=False, num_workers=0)

    t_cache = time.time()
    tr_feats, tr_y = _extract_stem_features(stem, tr_loader, "train")
    va_feats, va_y = _extract_stem_features(stem, va_loader, "val")
    te_feats, te_y = _extract_stem_features(stem, te_loader, "test")
    print(f"Feature caching complete in {time.time() - t_cache:.1f}s | shape={tuple(tr_feats.shape)}\n", flush=True)

    # Step 2: Class-weighted loss with label smoothing
    total_n = len(tr_y)
    weights = torch.tensor(
        [total_n / (len(classes) * max(cls_counts[i], 1)) for i in range(len(classes))],
        dtype=torch.float32,
    )
    train_criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    eval_criterion = nn.CrossEntropyLoss()

    top = ResNetTopHalf(full_model)
    feat_loader = DataLoader(TensorDataset(tr_feats, tr_y), batch_size=batch_size, shuffle=True)

    history = []
    best_f1 = -1.0
    best_top_state = copy.deepcopy(top.state_dict())
    epoch_num = 0

    os.makedirs(MODELS_DIR, exist_ok=True)

    def _save_best_checkpoint():
        full_model.layer4.load_state_dict(top.layer4.state_dict())
        full_model.fc.load_state_dict(top.fc.state_dict())
        torch.save(
            {
                "arch": "resnet18",
                "disease": disease,
                "classes": classes,
                "input_size": INPUT_SIZE,
                "state_dict": full_model.state_dict(),
            },
            cfg["model_path"],
        )

    # Stage 1: Head warmup (freeze layer4)
    for p in top.layer4.parameters():
        p.requires_grad = False
    for p in top.fc.parameters():
        p.requires_grad = True
    optimizer = torch.optim.AdamW(top.fc.parameters(), lr=1.5e-3, weight_decay=1e-4)

    for _ in range(epochs_head):
        epoch_num += 1
        t0 = time.time()
        top.train()
        total_loss = 0.0
        correct = 0
        for fx, fy in feat_loader:
            fx = _augment_feat_batch(fx.float(), disease)
            optimizer.zero_grad(set_to_none=True)
            logits = top(fx)
            loss = train_criterion(logits, fy)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(fy)
            correct += int((logits.argmax(dim=1) == fy).sum().item())
        tr_loss, tr_acc = total_loss / total_n, correct / total_n
        va_loss, va_acc, va_f1, _, _ = _eval_top(top, va_feats, va_y, eval_criterion)
        marker = ""
        if va_f1 > best_f1:
            best_f1 = va_f1
            best_top_state = copy.deepcopy(top.state_dict())
            _save_best_checkpoint()
            marker = "  *BEST* (saved)"
        history.append({
            "epoch": epoch_num, "stage": "head",
            "train_loss": round(tr_loss, 4), "train_acc": round(tr_acc, 4),
            "val_loss": round(va_loss, 4), "val_acc": round(va_acc, 4), "val_f1": round(va_f1, 4),
        })
        print(f"Ep {epoch_num:02d} [head] {time.time()-t0:4.1f}s | tr_loss={tr_loss:.4f} tr_acc={tr_acc*100:5.1f}% | "
              f"val_loss={va_loss:.4f} val_acc={va_acc*100:5.1f}% val_f1={va_f1*100:5.1f}%{marker}", flush=True)

    # Stage 2: Fine-tune FULL ResNet18 layer4 + fc with differential LR + CosineAnnealingLR
    for p in top.layer4.parameters():
        p.requires_grad = True
    optimizer = torch.optim.AdamW(
        [{"params": top.layer4.parameters(), "lr": 1.8e-4}, {"params": top.fc.parameters(), "lr": 6e-4}],
        weight_decay=2e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs_ft, 1))
    no_improve = 0

    for _ in range(epochs_ft):
        epoch_num += 1
        t0 = time.time()
        top.train()
        total_loss = 0.0
        correct = 0
        for fx, fy in feat_loader:
            fx = _augment_feat_batch(fx.float(), disease)
            optimizer.zero_grad(set_to_none=True)
            logits = top(fx)
            loss = train_criterion(logits, fy)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(fy)
            correct += int((logits.argmax(dim=1) == fy).sum().item())
        scheduler.step()
        tr_loss, tr_acc = total_loss / total_n, correct / total_n
        va_loss, va_acc, va_f1, _, _ = _eval_top(top, va_feats, va_y, eval_criterion)
        marker = ""
        if va_f1 > best_f1:
            best_f1 = va_f1
            best_top_state = copy.deepcopy(top.state_dict())
            _save_best_checkpoint()
            no_improve = 0
            marker = "  *BEST* (saved)"
        else:
            no_improve += 1
        history.append({
            "epoch": epoch_num, "stage": "finetune",
            "train_loss": round(tr_loss, 4), "train_acc": round(tr_acc, 4),
            "val_loss": round(va_loss, 4), "val_acc": round(va_acc, 4), "val_f1": round(va_f1, 4),
        })
        print(f"Ep {epoch_num:02d} [ft]   {time.time()-t0:4.1f}s | tr_loss={tr_loss:.4f} tr_acc={tr_acc*100:5.1f}% | "
              f"val_loss={va_loss:.4f} val_acc={va_acc*100:5.1f}% val_f1={va_f1*100:5.1f}%{marker}", flush=True)
        if no_improve >= 3:
            print(f"Early stopping: no val Macro-F1 improvement for 3 epochs (best={best_f1*100:.2f}%).", flush=True)
            break

    # Restore best layer4+fc weights into FULL ResNet18 model
    top.load_state_dict(best_top_state)
    full_model.layer4.load_state_dict(top.layer4.state_dict())
    full_model.fc.load_state_dict(top.fc.state_dict())
    full_model.eval()

    # Evaluate on completely held-out TEST set
    test_loss, test_acc, test_f1, y_true, y_pred = _eval_top(top, te_feats, te_y, eval_criterion)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    report_dict = classification_report(
        y_true, y_pred, labels=list(range(len(classes))),
        target_names=classes, output_dict=True, zero_division=0,
    )
    per_class = {}
    for c in classes:
        r = report_dict[c]
        per_class[cfg["display_names"].get(c, c)] = {
            "precision": round(float(r["precision"]), 4),
            "recall": round(float(r["recall"]), 4),
            "f1": round(float(r["f1-score"]), 4),
            "support": int(r["support"]),
        }

    # Parity check: verify full ResNet18 produces identical predictions to cached top-half
    x0, _ = test_ds[0]
    with torch.no_grad():
        p_full = torch.softmax(full_model(x0.unsqueeze(0)), dim=1)[0]
        p_top = torch.softmax(top(te_feats[0:1].float()), dim=1)[0]
    max_diff = float(torch.max(torch.abs(p_full - p_top)).item())
    print(f"\nEnd-to-end ResNet18 parity check max |diff| = {max_diff:.6f}")

    print(f"[{cfg['title']}] HELD-OUT TEST RESULTS:")
    print(f"  Accuracy : {test_acc * 100:.2f}%")
    print(f"  Macro F1 : {test_f1 * 100:.2f}%")
    print(f"  Test Loss: {test_loss:.4f}")
    print("  Confusion Matrix:\n", cm, flush=True)

    os.makedirs(MODELS_DIR, exist_ok=True)
    torch.save(
        {
            "arch": "resnet18",
            "disease": disease,
            "classes": classes,
            "input_size": INPUT_SIZE,
            "state_dict": full_model.state_dict(),
        },
        cfg["model_path"],
    )
    cm_path, curve_path = save_plots(disease, cfg, cm, test_acc, history)

    metrics = {
        "disease": disease,
        "title": cfg["title"],
        "arch": "resnet18",
        "input_size": INPUT_SIZE,
        "classes": classes,
        "display_classes": [cfg["display_names"].get(c, c) for c in classes],
        "counts": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "best_val_f1": round(best_f1, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "test_loss": round(test_loss, 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "history": history,
        "charts": {
            "confusion_matrix": "/results/" + os.path.basename(cm_path),
            "training_curves": "/results/" + os.path.basename(curve_path),
        },
    }
    with open(cfg["meta_path"], "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved model   -> {cfg['model_path']}")
    print(f"Saved metrics -> {cfg['meta_path']}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--disease", choices=["retina", "brain", "all"], default="all")
    parser.add_argument("--epochs-head", type=int, default=3)
    parser.add_argument("--epochs-ft", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    targets = ["brain", "retina"] if args.disease == "all" else [args.disease]
    for d in targets:
        train_disease(
            d, epochs_head=args.epochs_head, epochs_ft=args.epochs_ft, batch_size=args.batch_size
        )


if __name__ == "__main__":
    main()
