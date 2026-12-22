"""Simple PyTorch ResNet18 training script (Retina & Brain MRI).

Trains on manually downloaded images inside data/<disease>/{train,val,test}/
Saves:
  - models/<disease>_model.pt
  - models/<disease>_metrics.json
  - results/<disease>_confusion_matrix.png
  - results/<disease>_training_curves.png

Usage:
  python train_models.py --disease retina
  python train_models.py --disease brain
"""
import argparse
import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

ROOT = os.path.dirname(os.path.abspath(__file__))

# 1. Image resize & normalize (same format expected by ResNet18)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def evaluate(model, loader, loss_fn):
    """Calculate loss, accuracy, predictions and true labels."""
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            total_loss += loss.item() * len(labels)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
    acc = sum(p == t for p, t in zip(all_preds, all_labels)) / len(all_labels)
    return total_loss / len(all_labels), acc, all_labels, all_preds


def save_graphs(disease, classes, cm, acc, train_losses, val_losses, train_accs, val_accs):
    """Save confusion matrix and training loss/accuracy graphs."""
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)

    # Confusion Matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=20, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{disease.title()} Confusion Matrix ({acc * 100:.1f}%)")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    cm_path = os.path.join(ROOT, "results", f"{disease}_confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    # Loss & Accuracy Curves
    epochs = range(1, len(train_losses) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(epochs, train_losses, label="Train Loss")
    ax[0].plot(epochs, val_losses, label="Val Loss")
    ax[0].set_title("Loss")
    ax[0].legend()

    ax[1].plot(epochs, [a * 100 for a in train_accs], label="Train Acc %")
    ax[1].plot(epochs, [a * 100 for a in val_accs], label="Val Acc %")
    ax[1].set_title("Accuracy")
    ax[1].legend()

    fig.tight_layout()
    curve_path = os.path.join(ROOT, "results", f"{disease}_training_curves.png")
    fig.savefig(curve_path, dpi=150)
    plt.close(fig)


def train(disease, epochs=6):
    # 2. Load train, val and test folders
    data_dir = os.path.join(ROOT, "data", disease)
    train_ds = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=transform)
    val_ds = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=transform)
    test_ds = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=transform)
    classes = train_ds.classes

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    # 3. Load pre-trained ResNet18 and replace last layer for our 4 classes
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False        # freeze old layers
    for param in model.layer4.parameters():
        param.requires_grad = True         # fine-tune last block
    model.fc = nn.Sequential(nn.Dropout(0.35), nn.Linear(model.fc.in_features, len(classes)))

    # 4. Loss function & optimizer
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=0.0002
    )

    # 5. Training loop
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    best_acc = 0.0
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    model_path = os.path.join(ROOT, "models", f"{disease}_model.pt")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct = 0.0, 0
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (outputs.argmax(dim=1) == labels).sum().item()

        tr_loss = total_loss / len(train_ds)
        tr_acc = correct / len(train_ds)
        va_loss, va_acc, _, _ = evaluate(model, val_loader, loss_fn)

        train_losses.append(tr_loss)
        val_losses.append(va_loss)
        train_accs.append(tr_acc)
        val_accs.append(va_acc)
        print(f"Epoch {epoch}/{epochs} | Train Acc: {tr_acc*100:.1f}% | Val Acc: {va_acc*100:.1f}%")

        # Save best model
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({
                "arch": "resnet18",
                "disease": disease,
                "classes": classes,
                "input_size": 224,
                "state_dict": model.state_dict(),
            }, model_path)

    # 6. Test the best saved model & save graphs
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    te_loss, te_acc, y_true, y_pred = evaluate(model, test_loader, loss_fn)
    cm = confusion_matrix(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")

    save_graphs(disease, classes, cm, te_acc, train_losses, val_losses, train_accs, val_accs)
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True)
    per_class = {
        c: {
            "precision": round(report[c]["precision"], 4),
            "recall": round(report[c]["recall"], 4),
            "f1": round(report[c]["f1-score"], 4),
            "support": int(report[c]["support"]),
        }
        for c in classes
    }
    with open(os.path.join(ROOT, "models", f"{disease}_metrics.json"), "w") as f:
        json.dump({
            "disease": disease,
            "arch": "resnet18",
            "input_size": 224,
            "classes": classes,
            "counts": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
            "test_accuracy": round(te_acc, 4),
            "test_macro_f1": round(float(f1), 4),
            "test_loss": round(te_loss, 4),
            "confusion_matrix": cm.tolist(),
            "per_class": per_class,
            "charts": {
                "confusion_matrix": f"/results/{disease}_confusion_matrix.png",
                "training_curves": f"/results/{disease}_training_curves.png",
            },
        }, f, indent=2)

    print(f"Done! Test Accuracy: {te_acc * 100:.2f}% | Saved: {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--disease", choices=["retina", "brain"], required=True)
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    train(args.disease, epochs=args.epochs)
