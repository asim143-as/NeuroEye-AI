"""Real PyTorch transfer-learning models for MedSight v2.

Supports two real-world medical imaging models trained via train_models.py:
  1. Retina / Eye Disease (fundus photos):
       Cataract | Diabetic Retinopathy | Glaucoma | Normal
  2. Brain Tumor MRI (brain scans):
       Glioma | Meningioma | No Tumor | Pituitary

Includes:
  - Identical anatomical cropping used during training (zero train/test skew)
  - Real Grad-CAM heatmaps showing which anatomical region drove the prediction
  - Modality auto-detection (Retina vs Brain MRI) & out-of-domain warnings
  - Image quality diagnostics & educational clinical guidance
"""
import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

from .image_utils import analyze_brain_mri, check_image_quality, preprocess_for_model
from .preprocessing import analyze_retina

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

MODALITY_PATH = os.path.join(_ROOT, "modality_detector.json")

_EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

_MODEL_CACHE = {}
_META_CACHE = {}


def build_backbone(arch, num_classes, pretrained=False):
    """Build transfer-learning CNN and return (model, target_gradcam_layer)."""
    if arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.35),
            nn.Linear(in_features, num_classes),
        )
        return model, model.features[-1]
    elif arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.35),
            nn.Linear(in_features, num_classes),
        )
        return model, model.layer4[-1]
    elif arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.35),
            nn.Linear(in_features, num_classes),
        )
        return model, model.features[-1]
    raise ValueError(f"Unsupported architecture: {arch}")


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


def reload_caches():
    _MODEL_CACHE.clear()
    _META_CACHE.clear()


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
    """Heuristic + color/texture detector to distinguish Retina Fundus vs Brain MRI vs Other.

    Returns dict with predicted modality ('retina', 'brain', or 'unknown'), score, and warning.
    """
    if img_bgr is None or img_bgr.size == 0:
        return {"modality": "unknown", "confidence": 0.0, "is_grayscale_like": True}

    small = cv2.resize(img_bgr, (128, 128))
    b, g, r = cv2.split(small.astype(np.float32))
    # Channel difference measures true color vs grayscale MRI
    rg_diff = float(np.mean(np.abs(r - g)))
    rb_diff = float(np.mean(np.abs(r - b)))
    gb_diff = float(np.mean(np.abs(g - b)))
    chroma = (rg_diff + rb_diff + gb_diff) / 3.0

    # Retinal fundus photos are overwhelmingly warm/red-orange (R >= G > B in center)
    center = small[24:104, 24:104]
    cb, cg, cr = cv2.split(center.astype(np.float32))
    warm_mask = (cr > 30)
    warm_frac = float(np.mean(warm_mask))
    red_over_blue = float(np.mean(cr[warm_mask] - cb[warm_mask])) if warm_mask.any() else 0.0
    red_over_green = float(np.mean(cr[warm_mask] - cg[warm_mask])) if warm_mask.any() else 0.0

    # Dark outer corners typical of both circular fundus and padded MRI
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    corners = np.concatenate([
        gray[:12, :12].ravel(), gray[:12, -12:].ravel(),
        gray[-12:, :12].ravel(), gray[-12:, -12:].ravel(),
    ])
    dark_corners = float(np.mean(corners < 35))

    # Fundus signature: strong warm color (R noticeably > B)
    is_grayscale_like = chroma < 10.0
    if is_grayscale_like:
        # Grayscale image with dark background borders -> strongly Brain MRI
        conf = 0.92 if dark_corners > 0.65 else 0.70
        return {
            "modality": "brain",
            "confidence": round(conf, 3),
            "is_grayscale_like": True,
            "chroma": round(chroma, 2),
            "dark_corners": round(dark_corners, 2),
        }

    # Check retina-like warm tint (most fundus images have R-B > 35 and R > G)
    if red_over_blue > 28 and red_over_green > 8 and warm_frac > 0.35:
        conf = 0.94 if (dark_corners > 0.35 or red_over_blue > 55) else 0.78
        return {
            "modality": "retina",
            "confidence": round(conf, 3),
            "is_grayscale_like": False,
            "chroma": round(chroma, 2),
            "red_over_blue": round(red_over_blue, 2),
            "dark_corners": round(dark_corners, 2),
        }

    # Low-chroma tinted MRI (some MRI exports have slight bluish/warm cast)
    if chroma < 22.0 and dark_corners > 0.5:
        return {
            "modality": "brain",
            "confidence": 0.68,
            "is_grayscale_like": True,
            "chroma": round(chroma, 2),
            "dark_corners": round(dark_corners, 2),
        }

    # Neither classic fundus nor classic MRI (likely a natural photo, screenshot, etc.)
    return {
        "modality": "unknown",
        "confidence": 0.45,
        "is_grayscale_like": False,
        "chroma": round(chroma, 2),
        "red_over_blue": round(red_over_blue, 2),
        "dark_corners": round(dark_corners, 2),
    }


def _generate_gradcam(model, target_layer, tensor_x, class_idx, orig_bgr):
    """Compute Grad-CAM heatmap overlay on orig_bgr (resized to 256x256)."""
    activations = []
    gradients = []

    def fwd_hook(_module, _inp, out):
        activations.append(out.detach())

    def bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        x = tensor_x.clone().requires_grad_(True)
        logits = model(x)
        score = logits[0, class_idx]
        score.backward()
        act = activations[0][0]   # (C, H, W)
        grad = gradients[0][0]    # (C, H, W)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
        cam_max = cam.max()
        if cam_max > 1e-8:
            cam = cam / cam_max
        else:
            cam = np.zeros_like(cam)
    finally:
        h1.remove()
        h2.remove()

    base = cv2.resize(orig_bgr, (256, 256))
    cam_resized = cv2.resize(cam, (256, 256), interpolation=cv2.INTER_CUBIC)
    cam_uint8 = np.uint8(np.clip(cam_resized * 255, 0, 255))
    heatmap = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(base, 0.58, heatmap, 0.42, 0)
    return overlay


def predict_image(img_bgr, disease="auto"):
    """Run full real-world diagnosis pipeline with Grad-CAM, quality check, and OpenCV previews."""
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    elif img_bgr.shape[2] == 4:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR)

    quality = check_image_quality(img_bgr)
    mod_info = detect_modality(img_bgr)
    warnings = list(quality["issues"])

    requested = disease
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
            raise RuntimeError("No trained real models found in models/. Run train_models.py first.")
    else:
        if mod_info["modality"] == "unknown":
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
    model = entry["model"]
    classes = entry["classes"]

    pil_img, cropped_bgr = preprocess_for_model(img_bgr, disease=disease)
    tensor_x = _EVAL_TRANSFORM(pil_img).unsqueeze(0)

    # Prediction probabilities
    with torch.no_grad():
        logits = model(tensor_x)
        probs_t = torch.softmax(logits, dim=1)[0]
    probs = probs_t.numpy()
    pred_idx = int(np.argmax(probs))
    pred_key = classes[pred_idx]
    confidence = float(probs[pred_idx])

    # Normalized entropy as uncertainty check
    entropy = float(-np.sum(probs * np.log(probs + 1e-12)) / np.log(len(probs)))
    if confidence < 0.60 or entropy > 0.72:
        warnings.append(
            f"Low model confidence ({confidence * 100:.1f}%). Please verify this is a clear "
            f"{cfg['modality']} and consult a specialist."
        )

    # Real Grad-CAM heatmap explaining the prediction
    gradcam_img = _generate_gradcam(model, entry["target_layer"], tensor_x, pred_idx, cropped_bgr)

    # OpenCV visualization stages matching the modality
    if disease == "retina":
        analysis = analyze_retina(cropped_bgr)
        previews = {
            "green": analysis["stages"]["green"],
            "smoothed": analysis["stages"]["smoothed"],
            "enhanced": analysis["stages"]["enhanced"],
            "vessels": analysis["stages"]["vessels"],
        }
        annotated = analysis["annotated"]
        measurements = analysis["measurements"]
        disc_score = round(float(analysis["disc_score"]), 4)
        preview_labels = {
            "green": "Green channel",
            "smoothed": "Denoised (Median + Bilateral)",
            "enhanced": "CLAHE enhanced",
            "vessels": "Blood vessels",
            "annotated": "OpenCV contours (synthetic-tuned)",
        }
    else:
        analysis = analyze_brain_mri(cropped_bgr)
        previews = {
            "green": analysis["stages"]["grayscale"],
            "smoothed": analysis["stages"]["smoothed"],
            "enhanced": analysis["stages"]["enhanced"],
            "vessels": analysis["stages"]["mask"],
        }
        annotated = analysis["annotated"]
        measurements = analysis["measurements"]
        disc_score = 0.0
        preview_labels = {
            "green": "Grayscale MRI",
            "smoothed": "Denoised (Median + Bilateral)",
            "enhanced": "CLAHE enhanced",
            "vessels": "High-intensity mask",
            "annotated": "Bright regions & edges",
        }

    meta = get_metadata(disease) or {}
    prob_map = {
        cfg["display_names"].get(c, c): round(float(probs[i]), 4)
        for i, c in enumerate(classes)
    }
    sorted_probs = dict(sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True))
    info = cfg["info"].get(pred_key, {"severity": "Unknown", "summary": "", "advice": ""})

    return {
        "disease_key": disease,
        "disease_title": cfg["title"],
        "requested_mode": requested,
        "detected_modality": mod_info,
        "model_used": f"PyTorch {entry['arch'].upper()} trained on real {cfg['title']} dataset"
                      + (f" ({meta['test_accuracy'] * 100:.1f}% test acc)" if meta.get("test_accuracy") else ""),
        "prediction": cfg["display_names"].get(pred_key, pred_key),
        "prediction_key": pred_key,
        "confidence": round(confidence, 4),
        "probabilities": sorted_probs,
        "info": info,
        "warnings": warnings,
        "quality": quality,
        "template_match_score": disc_score,
        "measurements": measurements,
        "previews": previews,
        "preview_labels": preview_labels,
        "annotated": annotated,
        "gradcam": gradcam_img,
        "cropped_original": cv2.resize(cropped_bgr, (256, 256)),
    }
