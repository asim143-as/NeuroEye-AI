"""PyTorch ResNet18 inference engine for NeuroEye AI / MedSight.

Supports two fine-tuned real-world medical imaging models:
  1. Retina / Eye Disease (fundus photos):
       Cataract | Diabetic Retinopathy | Glaucoma | Normal
  2. Brain Tumor MRI (brain scans):
       Glioma | Meningioma | No Tumor | Pituitary

Includes anatomical cropping (identical to training), modality auto-detection,
image quality checks, OpenCV CLAHE enhancement, and Grad-CAM heatmaps.
"""
import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

from .image_utils import (
    check_image_quality,
    enhance_brain,
    enhance_retina,
    preprocess_for_model,
)

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DISEASE_CONFIG = {
    "retina": {
        "title": "Retina / Eye Disease",
        "short_title": "Retina",
        "modality": "Fundus Photograph",
        "model_path": os.path.join(_ROOT, "retina_model.pt"),
        "meta_path": os.path.join(_ROOT, "retina_metrics.json"),
        "classes": ["cataract", "diabetic_retinopathy", "glaucoma", "normal"],
        "display_names": {
            "cataract": "Cataract",
            "diabetic_retinopathy": "Diabetic Retinopathy",
            "glaucoma": "Glaucoma",
            "normal": "Normal Retina",
        },
        "info": {
            "cataract": {
                "severity": "Moderate",
                "summary": "Clouding of the eye's lens causing hazy or glare-sensitive fundus appearance.",
                "advice": "Consult an ophthalmologist for a slit-lamp exam and discussion of lens care or surgery options.",
            },
            "diabetic_retinopathy": {
                "severity": "High",
                "summary": "Signs consistent with retinal vascular changes (microaneurysms, exudates, or hemorrhages).",
                "advice": "Seek prompt ophthalmologist evaluation and maintain strict blood sugar, blood pressure, and lipid control.",
            },
            "glaucoma": {
                "severity": "High",
                "summary": "Optic nerve head features suggestive of glaucomatous cupping or retinal nerve fiber changes.",
                "advice": "Arrange an urgent eye exam including intraocular pressure (IOP) check and visual field testing.",
            },
            "normal": {
                "severity": "Low",
                "summary": "No obvious signs of cataract, diabetic retinopathy, or glaucoma detected by the model.",
                "advice": "Continue routine annual eye check-ups, especially if you have diabetes or family history.",
            },
        },
    },
    "brain": {
        "title": "Brain Tumor MRI",
        "short_title": "Brain MRI",
        "modality": "Brain MRI Scan",
        "model_path": os.path.join(_ROOT, "brain_model.pt"),
        "meta_path": os.path.join(_ROOT, "brain_metrics.json"),
        "classes": ["glioma", "meningioma", "notumor", "pituitary"],
        "display_names": {
            "glioma": "Glioma Tumor",
            "meningioma": "Meningioma Tumor",
            "notumor": "No Tumor",
            "pituitary": "Pituitary Tumor",
        },
        "info": {
            "glioma": {
                "severity": "High",
                "summary": "MRI pattern resembles a glioma — a tumor arising from glial cells inside the brain tissue.",
                "advice": "Consult a neurologist or neurosurgeon promptly for radiologist-confirmed multi-sequence MRI review.",
            },
            "meningioma": {
                "severity": "Moderate-High",
                "summary": "MRI pattern resembles a meningioma — typically a tumor growing from the protective membranes (meninges).",
                "advice": "Schedule a specialist review with a radiologist/neurosurgeon to confirm location, size, and monitoring plan.",
            },
            "notumor": {
                "severity": "Low",
                "summary": "No clear tumor mass pattern detected on this MRI slice by the model.",
                "advice": "Always confirm MRI results with a qualified radiologist, especially if symptoms persist.",
            },
            "pituitary": {
                "severity": "Moderate-High",
                "summary": "MRI pattern resembles a pituitary region tumor near the base of the brain.",
                "advice": "Consult an endocrinologist and neurologist/neurosurgeon for hormonal workup and formal MRI confirmation.",
            },
        },
    },
}

_EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

_MODEL_CACHE = {}
_META_CACHE = {}


def build_backbone(arch, num_classes, pretrained=False):
    """Build fine-tuned ResNet18 CNN and return (model, target_gradcam_layer)."""
    if arch != "resnet18":
        raise ValueError(f"Unsupported architecture: {arch}")
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.35),
        nn.Linear(in_features, num_classes),
    )
    return model, model.layer4[-1]


def is_available(disease):
    cfg = DISEASE_CONFIG.get(disease)
    return bool(cfg and os.path.exists(cfg["model_path"]))


def available_diseases():
    return [d for d in DISEASE_CONFIG if is_available(d)]


def get_metadata(disease):
    if disease in _META_CACHE:
        return _META_CACHE[disease]
    cfg = DISEASE_CONFIG.get(disease)
    if not cfg or not os.path.exists(cfg["meta_path"]):
        return None
    with open(cfg["meta_path"], encoding="utf-8") as f:
        meta = json.load(f)
    _META_CACHE[disease] = meta
    return meta


def _load_model(disease):
    if disease in _MODEL_CACHE:
        return _MODEL_CACHE[disease]
    cfg = DISEASE_CONFIG[disease]
    ckpt = torch.load(cfg["model_path"], map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", "resnet18")
    classes = ckpt.get("classes", cfg["classes"])
    model, target_layer = build_backbone(arch, len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    entry = {"model": model, "target_layer": target_layer, "arch": arch, "classes": classes}
    _MODEL_CACHE[disease] = entry
    return entry


def detect_modality(img_bgr):
    """Detect whether an image is a Retina Fundus photo, Brain MRI scan, or unknown."""
    if img_bgr is None or img_bgr.size == 0:
        return {"modality": "unknown", "confidence": 0.0, "is_grayscale_like": True}

    small = cv2.resize(img_bgr, (128, 128))
    b, g, r = cv2.split(small.astype(np.float32))
    chroma = (
        float(np.mean(np.abs(r - g)))
        + float(np.mean(np.abs(r - b)))
        + float(np.mean(np.abs(g - b)))
    ) / 3.0

    center = small[24:104, 24:104]
    cb, cg, cr = cv2.split(center.astype(np.float32))
    warm_mask = cr > 30
    warm_frac = float(np.mean(warm_mask))
    red_over_blue = float(np.mean(cr[warm_mask] - cb[warm_mask])) if warm_mask.any() else 0.0
    red_over_green = float(np.mean(cr[warm_mask] - cg[warm_mask])) if warm_mask.any() else 0.0

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    corners = np.concatenate([
        gray[:12, :12].ravel(), gray[:12, -12:].ravel(),
        gray[-12:, :12].ravel(), gray[-12:, -12:].ravel(),
    ])
    dark_corners = float(np.mean(corners < 35))

    if chroma < 10.0:
        return {
            "modality": "brain",
            "confidence": 0.92 if dark_corners > 0.65 else 0.70,
            "is_grayscale_like": True,
        }
    if red_over_blue > 28 and red_over_green > 8 and warm_frac > 0.35:
        return {
            "modality": "retina",
            "confidence": 0.94 if (dark_corners > 0.35 or red_over_blue > 55) else 0.78,
            "is_grayscale_like": False,
        }
    if chroma < 22.0 and dark_corners > 0.5:
        return {
            "modality": "brain",
            "confidence": 0.68,
            "is_grayscale_like": True,
        }
    return {"modality": "unknown", "confidence": 0.45, "is_grayscale_like": False}


def _generate_gradcam(model, target_layer, tensor_x, class_idx, orig_bgr):
    """Compute Grad-CAM heatmap overlay on orig_bgr (resized to 256x256)."""
    activations, gradients = [], []

    h1 = target_layer.register_forward_hook(lambda _m, _i, out: activations.append(out.detach()))
    h2 = target_layer.register_full_backward_hook(lambda _m, _gi, gout: gradients.append(gout[0].detach()))
    try:
        model.zero_grad(set_to_none=True)
        x = tensor_x.clone().requires_grad_(True)
        logits = model(x)
        logits[0, class_idx].backward()
        act = activations[0][0]
        grad = gradients[0][0]
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
        cam = cam / cam.max() if cam.max() > 1e-8 else np.zeros_like(cam)
    finally:
        h1.remove()
        h2.remove()

    base = cv2.resize(orig_bgr, (256, 256))
    cam_resized = cv2.resize(cam, (256, 256), interpolation=cv2.INTER_CUBIC)
    heatmap = cv2.applyColorMap(np.uint8(np.clip(cam_resized * 255, 0, 255)), cv2.COLORMAP_JET)
    return cv2.addWeighted(base, 0.58, heatmap, 0.42, 0)


def predict_image(img_bgr, disease="auto"):
    """Run inference, quality/modality checks, OpenCV CLAHE preview, and Grad-CAM."""
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    elif img_bgr.shape[2] == 4:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR)

    quality = check_image_quality(img_bgr)
    mod_info = detect_modality(img_bgr)
    warnings = list(quality["issues"])

    if disease == "auto":
        if mod_info["modality"] in ("retina", "brain") and is_available(mod_info["modality"]):
            disease = mod_info["modality"]
        elif is_available("retina"):
            disease = "retina"
            warnings.append(
                "Could not confidently identify image type as a retina fundus photo or brain MRI. "
                "Please upload a clear medical scan or select the disease tab manually."
            )
        elif is_available("brain"):
            disease = "brain"
        else:
            raise RuntimeError("No trained models found in models/. Run train_models.py first.")
    elif mod_info["modality"] == "unknown":
        warnings.append(
            f"This image does not look like a typical {DISEASE_CONFIG[disease]['modality']}. "
            "Predictions on unrelated photos (selfies, screenshots, objects) are not valid."
        )
    elif mod_info["modality"] != disease:
        other_title = DISEASE_CONFIG[mod_info["modality"]]["title"]
        warnings.append(
            f"Possible modality mismatch: this looks more like a {other_title} image "
            f"than a {DISEASE_CONFIG[disease]['modality']}."
        )

    if not is_available(disease):
        raise RuntimeError(f"Model '{disease}' is not trained yet. Run: python train_models.py --disease {disease}")

    entry = _load_model(disease)
    cfg = DISEASE_CONFIG[disease]
    classes = entry["classes"]

    pil_img, cropped_bgr = preprocess_for_model(img_bgr, disease=disease)
    tensor_x = _EVAL_TRANSFORM(pil_img).unsqueeze(0)

    with torch.no_grad():
        probs = torch.softmax(entry["model"](tensor_x), dim=1)[0].numpy()

    pred_idx = int(np.argmax(probs))
    pred_key = classes[pred_idx]
    confidence = float(probs[pred_idx])

    entropy = float(-np.sum(probs * np.log(probs + 1e-12)) / np.log(len(probs)))
    if confidence < 0.60 or entropy > 0.72:
        warnings.append(
            f"Low model confidence ({confidence * 100:.1f}%). Please verify this is a clear "
            f"{cfg['modality']} and consult a specialist."
        )

    gradcam_img = _generate_gradcam(entry["model"], entry["target_layer"], tensor_x, pred_idx, cropped_bgr)

    if disease == "retina":
        enhanced_img = enhance_retina(cropped_bgr)
        enhanced_label = "CLAHE Enhanced (Green Ch.)"
    else:
        enhanced_img = enhance_brain(cropped_bgr)
        enhanced_label = "CLAHE Enhanced (MRI)"

    meta = get_metadata(disease) or {}
    prob_map = {cfg["display_names"].get(c, c): round(float(probs[i]), 4) for i, c in enumerate(classes)}
    sorted_probs = dict(sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True))
    info = cfg["info"].get(pred_key, {"severity": "Unknown", "summary": "", "advice": ""})

    return {
        "disease_key": disease,
        "disease_title": cfg["title"],
        "detected_modality": mod_info,
        "model_used": f"Fine-tuned PyTorch {entry['arch'].upper()}"
                      + (f" ({meta['test_accuracy'] * 100:.1f}% test acc)" if meta.get("test_accuracy") else ""),
        "prediction": cfg["display_names"].get(pred_key, pred_key),
        "prediction_key": pred_key,
        "confidence": round(confidence, 4),
        "probabilities": sorted_probs,
        "info": info,
        "warnings": warnings,
        "enhanced": enhanced_img,
        "enhanced_label": enhanced_label,
        "gradcam": gradcam_img,
        "cropped_original": cv2.resize(cropped_bgr, (256, 256)),
    }
