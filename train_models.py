"""Fine-tune PyTorch ResNet18 models on Retina & Brain MRI datasets (data/).

Usage:  python train_models.py --disease retina   (or: brain | all)
"""
import argparse, copy, json, os
from collections import Counter

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms

from medsight.image_utils import preprocess_for_model
from medsight.real_models import DISEASE_CONFIG, IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE, build_backbone

ROOT = os.path.dirname(os.path.abspath(__file__))
EVAL_TF = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class MedicalDataset(Dataset):
    def __init__(self, split_dir, classes, disease):
        self.disease = disease
        self.samples = [
            (os.path.join(split_dir, c, f), i)
            for i, c in enumerate(classes)
            for f in sorted(os.listdir(os.path.join(split_dir, c)))
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        self.labels = [y for _, y in self.samples]

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        pil_img, _ = preprocess_for_model(cv2.imread(path), disease=self.disease)
        return EVAL_TF(pil_img), label


class ResNetTop(nn.Module):
    """Trainable top half of ResNet18 (layer4 + avgpool + 4-class fc head)."""
    def __init__(self, model):
        super().__init__()
        self.layer4, self.avgpool, self.fc = model.layer4, model.avgpool, model.fc
        self.drop = nn.Dropout2d(0.15)

    def forward(self, x):
        if self.training: x = self.drop(x)
        return self.fc(torch.flatten(self.avgpool(self.layer4(x)), 1))


def cache_features(stem, ds):
    """Pass frozen conv1..layer3 once per image for fast CPU training."""
    stem.eval()
    feats, ys = [], []
    with torch.no_grad():
        for x, y in DataLoader(ds, batch_size=64):
            feats.append(stem(x).half()); ys.append(y.long())
    return torch.cat(feats), torch.cat(ys)


def evaluate(top, feats, labels, loss_fn):
    top.eval()
    preds, trues, loss_sum = [], [], 0.0
    with torch.no_grad():
        for x, y in DataLoader(TensorDataset(feats, labels), batch_size=64):
            out = top(x.float())
            loss_sum += loss_fn(out, y).item() * len(y)
            preds += out.argmax(1).tolist(); trues += y.tolist()
    acc = float(np.mean(np.array(preds) == np.array(trues)))
    f1 = float(f1_score(trues, preds, average="macro", zero_division=0))
    return loss_sum / len(trues), acc, f1, trues, preds


def save_plots(disease, cfg, cm, acc, history):
    res_dir = os.path.join(ROOT, "results")
    os.makedirs(res_dir, exist_ok=True)
    names = [cfg["display_names"][c] for c in cfg["classes"]]

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.colorbar(ax.imshow(cm, cmap="Blues"), ax=ax, fraction=0.046)
    ax.set_xticks(range(len(names)), names, rotation=20, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set(xlabel="Predicted", ylabel="Actual", title=f"{cfg['title']} ({acc*100:.1f}%)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "#0f172a", fontweight="bold")
    fig.tight_layout()
    cm_path = os.path.join(res_dir, f"{disease}_confusion_matrix.png")
    fig.savefig(cm_path, dpi=150); plt.close(fig)

    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(ep, [h["train_loss"] for h in history], "o-", label="Train")
    ax[0].plot(ep, [h["val_loss"] for h in history], "o-", label="Val")
    ax[0].set(title="Loss", xlabel="Epoch"); ax[0].grid(alpha=0.3); ax[0].legend()
    ax[1].plot(ep, [h["train_acc"]*100 for h in history], "o-", label="Train %")
    ax[1].plot(ep, [h["val_acc"]*100 for h in history], "o-", label="Val %")
    ax[1].set(title="Accuracy", xlabel="Epoch"); ax[1].grid(alpha=0.3); ax[1].legend()
    fig.tight_layout()
    curve_path = os.path.join(res_dir, f"{disease}_training_curves.png")
    fig.savefig(curve_path, dpi=150); plt.close(fig)
    return cm_path, curve_path


def train_disease(disease, epochs_head=2, epochs_ft=6, batch_size=32):
    cfg, classes = DISEASE_CONFIG[disease], DISEASE_CONFIG[disease]["classes"]
    split_root = os.path.join(ROOT, "data", disease)
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    torch.manual_seed(42); np.random.seed(42)

    train_ds = MedicalDataset(os.path.join(split_root, "train"), classes, disease)
    val_ds   = MedicalDataset(os.path.join(split_root, "val"), classes, disease)
    test_ds  = MedicalDataset(os.path.join(split_root, "test"), classes, disease)

    model, _ = build_backbone("resnet18", len(classes), pretrained=True)
    stem = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool,
                         model.layer1, model.layer2, model.layer3)
    tr_f, tr_y = cache_features(stem, train_ds)
    va_f, va_y = cache_features(stem, val_ds)
    te_f, te_y = cache_features(stem, test_ds)

    counts = Counter(train_ds.labels)
    w = torch.tensor([len(tr_y) / (len(classes) * counts[i]) for i in range(len(classes))])
    tr_loss_fn, ev_loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05), nn.CrossEntropyLoss()

    top = ResNetTop(model)
    loader = DataLoader(TensorDataset(tr_f, tr_y), batch_size=batch_size, shuffle=True)
    best_f1, best_state, history, no_imp, epoch = -1.0, copy.deepcopy(top.state_dict()), [], 0, 0

    stages = [
        ("head", epochs_head, False, torch.optim.AdamW(top.fc.parameters(), lr=1.5e-3, weight_decay=1e-4)),
        ("ft", epochs_ft, True, torch.optim.AdamW(
            [{"params": top.layer4.parameters(), "lr": 1.8e-4}, {"params": top.fc.parameters(), "lr": 6e-4}],
            weight_decay=2e-4)),
    ]

    for stage, n_ep, unfreeze, opt in stages:
        for p in top.layer4.parameters(): p.requires_grad = unfreeze
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_ep, 1)) if unfreeze else None
        for _ in range(n_ep):
            epoch += 1; top.train(); ls, ok = 0.0, 0
            for x, y in loader:
                x = x.float()
                flip = torch.rand(x.size(0)) < 0.5
                if flip.any(): x = x.clone(); x[flip] = torch.flip(x[flip], [-1])
                x = x + 0.03 * torch.randn_like(x)
                opt.zero_grad(set_to_none=True)
                out = top(x); loss = tr_loss_fn(out, y); loss.backward(); opt.step()
                ls += loss.item() * len(y); ok += int((out.argmax(1) == y).sum())
            if sched: sched.step()
            va_loss, va_acc, va_f1, _, _ = evaluate(top, va_f, va_y, ev_loss_fn)
            history.append({"epoch": epoch, "stage": stage, "train_loss": round(ls/len(tr_y), 4),
                            "train_acc": round(ok/len(tr_y), 4), "val_loss": round(va_loss, 4),
                            "val_acc": round(va_acc, 4), "val_f1": round(va_f1, 4)})
            if va_f1 > best_f1:
                best_f1, best_state, no_imp = va_f1, copy.deepcopy(top.state_dict()), 0
                model.layer4.load_state_dict(top.layer4.state_dict())
                model.fc.load_state_dict(top.fc.state_dict())
                torch.save({"arch": "resnet18", "disease": disease, "classes": classes,
                            "input_size": INPUT_SIZE, "state_dict": model.state_dict()}, cfg["model_path"])
            else:
                no_imp += 1
            print(f"Ep {epoch:02d} [{stage:4s}] val_acc={va_acc*100:.1f}% val_f1={va_f1*100:.1f}%")
            if unfreeze and no_imp >= 3: break

    top.load_state_dict(best_state)
    te_loss, te_acc, te_f1, y_true, y_pred = evaluate(top, te_f, te_y, ev_loss_fn)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    rep = classification_report(y_true, y_pred, target_names=classes, output_dict=True, zero_division=0)
    per_class = {cfg["display_names"][c]: {k: round(float(rep[c][m]), 4) for k, m in
                 [("precision", "precision"), ("recall", "recall"), ("f1", "f1-score")]} | {"support": int(rep[c]["support"])}
                 for c in classes}
    cm_path, curve_path = save_plots(disease, cfg, cm, te_acc, history)
    with open(cfg["meta_path"], "w", encoding="utf-8") as f:
        json.dump({
            "disease": disease, "title": cfg["title"], "arch": "resnet18", "input_size": INPUT_SIZE,
            "classes": classes, "counts": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
            "test_accuracy": round(te_acc, 4), "test_macro_f1": round(te_f1, 4), "test_loss": round(te_loss, 4),
            "confusion_matrix": cm.tolist(), "per_class": per_class, "history": history,
            "charts": {"confusion_matrix": "/results/" + os.path.basename(cm_path),
                       "training_curves": "/results/" + os.path.basename(curve_path)},
        }, f, indent=2)
    print(f"DONE {disease} | Test Acc: {te_acc*100:.2f}% | Macro F1: {te_f1*100:.2f}%")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--disease", choices=["retina", "brain", "all"], default="all")
    args = p.parse_args()
    for d in (["brain", "retina"] if args.disease == "all" else [args.disease]):
        train_disease(d)
