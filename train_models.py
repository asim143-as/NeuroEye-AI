"""Train fine-tuned PyTorch ResNet18 models for Retina & Brain MRI datasets.

Fast 2-stage transfer learning (CPU-friendly):
  1. Cache frozen ResNet18 (conv1..layer3) spatial feature maps once.
  2. Warm up the 4-class head (fc), then fine-tune layer4 + fc with AdamW.
  3. Save best checkpoint to models/<disease>_model.pt and metrics to models/<disease>_metrics.json.

Usage:
  python train_models.py --disease retina
  python train_models.py --disease brain
  python train_models.py --disease all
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

EVAL_TF = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class MedicalDataset(Dataset):
    def __init__(self, split_dir, classes, disease):
        self.disease = disease
        self.samples = [
            (os.path.join(split_dir, cls, f), idx)
            for idx, cls in enumerate(classes)
            for f in sorted(os.listdir(os.path.join(split_dir, cls)))
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        self.labels = [lbl for _, lbl in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        pil_img, _ = preprocess_for_model(img_bgr, disease=self.disease)
        return EVAL_TF(pil_img), label


class ResNetTop(nn.Module):
    """ResNet18 layer4 + avgpool + 4-class classifier head."""
    def __init__(self, model):
        super().__init__()
        self.layer4 = model.layer4
        self.avgpool = model.avgpool
        self.fc = model.fc
        self.drop = nn.Dropout2d(p=0.15)

    def forward(self, x):
        if self.training:
            x = self.drop(x)
        return self.fc(torch.flatten(self.avgpool(self.layer4(x)), 1))


def cache_features(stem, dataset, name, batch_size=64):
    """Extract frozen conv1..layer3 features once as float16."""
    stem.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    feats, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            feats.append(stem(x).to(torch.float16))
            labels.append(y.to(torch.int64))
    print(f"  Cached {name:5s}: {len(dataset)} images", flush=True)
    return torch.cat(feats), torch.cat(labels)


def augment_features(x, disease):
    """Lightweight augmentation on cached feature maps."""
    flip_h = torch.rand(x.size(0)) < 0.5
    if flip_h.any():
        x = x.clone()
        x[flip_h] = torch.flip(x[flip_h], dims=[-1])
    if disease == "retina":
        flip_v = torch.rand(x.size(0)) < 0.35
        if flip_v.any():
            x[flip_v] = torch.flip(x[flip_v], dims=[-2])
    return x + 0.03 * torch.randn_like(x)


def evaluate(top, feats, labels, criterion, batch_size=64):
    top.eval()
    preds, trues, total_loss = [], [], 0.0
    with torch.no_grad():
        for fx, fy in DataLoader(TensorDataset(feats, labels), batch_size=batch_size):
            logits = top(fx.float())
            total_loss += criterion(logits, fy).item() * len(fy)
            preds.extend(logits.argmax(dim=1).tolist())
            trues.extend(fy.tolist())
    acc = float(np.mean(np.array(preds) == np.array(trues)))
    f1 = float(f1_score(trues, preds, average="macro", zero_division=0))
    return total_loss / max(len(trues), 1), acc, f1, trues, preds


def run_epoch(top, loader, criterion, optimizer, disease):
    top.train()
    loss_sum, correct, total = 0.0, 0, 0
    for fx, fy in loader:
        fx = augment_features(fx.float(), disease)
        optimizer.zero_grad(set_to_none=True)
        logits = top(fx)
        loss = criterion(logits, fy)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(fy)
        correct += int((logits.argmax(dim=1) == fy).sum().item())
        total += len(fy)
    return loss_sum / max(total, 1), correct / max(total, 1)


def save_plots(disease, cfg, cm, accuracy, history):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    labels = [cfg["display_names"][c] for c in cfg["classes"]]

    # Confusion Matrix
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=22, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set(xlabel="Predicted", ylabel="Actual", title=f"{cfg['title']} — Confusion Matrix ({accuracy*100:.1f}%)")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "#0f172a", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    cm_path = os.path.join(RESULTS_DIR, f"{disease}_confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    # Loss & Accuracy Curves
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.0))
    ax[0].plot(ep, [h["train_loss"] for h in history], marker="o", label="Train")
    ax[0].plot(ep, [h["val_loss"] for h in history], marker="o", label="Val")
    ax[0].set(title=f"{cfg['title']} — Loss", xlabel="Epoch", ylabel="Loss")
    ax[0].grid(alpha=0.3); ax[0].legend()

    ax[1].plot(ep, [h["train_acc"] * 100 for h in history], marker="o", label="Train Acc %")
    ax[1].plot(ep, [h["val_acc"] * 100 for h in history], marker="o", label="Val Acc %")
    ax[1].set(title=f"{cfg['title']} — Accuracy", xlabel="Epoch", ylabel="%")
    ax[1].grid(alpha=0.3); ax[1].legend()

    fig.tight_layout()
    curve_path = os.path.join(RESULTS_DIR, f"{disease}_training_curves.png")
    fig.savefig(curve_path, dpi=150)
    plt.close(fig)
    return cm_path, curve_path


def train_disease(disease, epochs_head=2, epochs_ft=6, batch_size=32):
    cfg = DISEASE_CONFIG[disease]
    classes = cfg["classes"]
    split_root = os.path.join(DATA_DIR, disease)
    os.makedirs(MODELS_DIR, exist_ok=True)

    torch.manual_seed(42)
    np.random.seed(42)
    print(f"\n=== Training {cfg['title']} (ResNet18) ===", flush=True)

    train_ds = MedicalDataset(os.path.join(split_root, "train"), classes, disease)
    val_ds = MedicalDataset(os.path.join(split_root, "val"), classes, disease)
    test_ds = MedicalDataset(os.path.join(split_root, "test"), classes, disease)

    model, _ = build_backbone("resnet18", len(classes), pretrained=True)
    stem = nn.Sequential(
        model.conv1, model.bn1, model.relu, model.maxpool,
        model.layer1, model.layer2, model.layer3,
    )

    tr_f, tr_y = cache_features(stem, train_ds, "train")
    va_f, va_y = cache_features(stem, val_ds, "val")
    te_f, te_y = cache_features(stem, test_ds, "test")

    counts = Counter(train_ds.labels)
    weights = torch.tensor([len(tr_y) / (len(classes) * counts[i]) for i in range(len(classes))])
    train_loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    eval_loss_fn = nn.CrossEntropyLoss()

    top = ResNetTop(model)
    feat_loader = DataLoader(TensorDataset(tr_f, tr_y), batch_size=batch_size, shuffle=True)
    best_f1, best_state, history, no_improve = -1.0, copy.deepcopy(top.state_dict()), [], 0

    def save_best():
        model.layer4.load_state_dict(top.layer4.state_dict())
        model.fc.load_state_dict(top.fc.state_dict())
        torch.save({"arch": "resnet18", "disease": disease, "classes": classes,
                    "input_size": INPUT_SIZE, "state_dict": model.state_dict()}, cfg["model_path"])

    # Stage 1: Head warmup | Stage 2: Fine-tune layer4 + fc
    stages = [
        ("head", epochs_head, False, torch.optim.AdamW(top.fc.parameters(), lr=1.5e-3, weight_decay=1e-4)),
        ("ft", epochs_ft, True, torch.optim.AdamW(
            [{"params": top.layer4.parameters(), "lr": 1.8e-4}, {"params": top.fc.parameters(), "lr": 6e-4}],
            weight_decay=2e-4,
        )),
    ]

    epoch = 0
    for stage_name, n_epochs, unfreeze_l4, opt in stages:
        for p in top.layer4.parameters():
            p.requires_grad = unfreeze_l4
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 1)) if unfreeze_l4 else None
        for _ in range(n_epochs):
            epoch += 1
            t0 = time.time()
            tr_loss, tr_acc = run_epoch(top, feat_loader, train_loss_fn, opt, disease)
            if sched:
                sched.step()
            va_loss, va_acc, va_f1, _, _ = evaluate(top, va_f, va_y, eval_loss_fn)
            tag = ""
            if va_f1 > best_f1:
                best_f1, best_state, no_improve = va_f1, copy.deepcopy(top.state_dict()), 0
                save_best()
                tag = " *BEST*"
            else:
                no_improve += 1
            history.append({
                "epoch": epoch, "stage": stage_name,
                "train_loss": round(tr_loss, 4), "train_acc": round(tr_acc, 4),
                "val_loss": round(va_loss, 4), "val_acc": round(va_acc, 4), "val_f1": round(va_f1, 4),
            })
            print(f"Ep {epoch:02d} [{stage_name:4s}] {time.time()-t0:5.1f}s | "
                  f"tr_acc={tr_acc*100:5.1f}% val_acc={va_acc*100:5.1f}% val_f1={va_f1*100:5.1f}%{tag}", flush=True)
            if unfreeze_l4 and no_improve >= 3:
                print("Early stopping.", flush=True)
                break

    # Final evaluation on held-out test set
    top.load_state_dict(best_state)
    test_loss, test_acc, test_f1, y_true, y_pred = evaluate(top, te_f, te_y, eval_loss_fn)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    report = classification_report(y_true, y_pred, labels=list(range(len(classes))),
                                   target_names=classes, output_dict=True, zero_division=0)
    per_class = {
        cfg["display_names"][c]: {
            "precision": round(float(report[c]["precision"]), 4),
            "recall": round(float(report[c]["recall"]), 4),
            "f1": round(float(report[c]["f1-score"]), 4),
            "support": int(report[c]["support"]),
        }
        for c in classes
    }

    cm_path, curve_path = save_plots(disease, cfg, cm, test_acc, history)
    metrics = {
        "disease": disease, "title": cfg["title"], "arch": "resnet18", "input_size": INPUT_SIZE,
        "classes": classes, "display_classes": [cfg["display_names"][c] for c in classes],
        "counts": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "best_val_f1": round(best_f1, 4), "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4), "test_loss": round(test_loss, 4),
        "confusion_matrix": cm.tolist(), "per_class": per_class, "history": history,
        "charts": {
            "confusion_matrix": "/results/" + os.path.basename(cm_path),
            "training_curves": "/results/" + os.path.basename(curve_path),
        },
    }
    with open(cfg["meta_path"], "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"TEST Acc: {test_acc*100:.2f}% | Macro F1: {test_f1*100:.2f}% | Saved -> {cfg['model_path']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--disease", choices=["retina", "brain", "all"], default="all")
    parser.add_argument("--epochs-head", type=int, default=2)
    parser.add_argument("--epochs-ft", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    for target in (["brain", "retina"] if args.disease == "all" else [args.disease]):
        train_disease(target, args.epochs_head, args.epochs_ft, args.batch_size)
