"""Shared OpenCV preprocessing utilities (used at BOTH training and inference)."""
import cv2
import numpy as np
from PIL import Image


def crop_fundus_circle(img_bgr, tol=10):
    """Trim black margins around a retinal fundus photo."""
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    mask = gray > tol
    if mask.mean() < 0.05 or mask.mean() > 0.98:
        return img_bgr
    rmin, rmax = np.where(np.any(mask, axis=1))[0][[0, -1]]
    cmin, cmax = np.where(np.any(mask, axis=0))[0][[0, -1]]
    if (rmax - rmin + 1) < 0.25 * img_bgr.shape[0] or (cmax - cmin + 1) < 0.25 * img_bgr.shape[1]:
        return img_bgr
    return img_bgr[rmin:rmax + 1, cmin:cmax + 1]


def crop_brain_bbox(img_bgr, tol=12):
    """Trim outer black padding around a brain MRI scan."""
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    mask = cv2.GaussianBlur(gray, (5, 5), 0) > tol
    if mask.mean() < 0.05 or mask.mean() > 0.98:
        return img_bgr
    contours, _ = cv2.findContours(mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img_bgr
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if h < 0.25 * img_bgr.shape[0] or w < 0.25 * img_bgr.shape[1]:
        return img_bgr
    pad = max(4, int(0.03 * max(w, h)))
    return img_bgr[max(0, y - pad):min(img_bgr.shape[0], y + h + pad),
                   max(0, x - pad):min(img_bgr.shape[1], x + w + pad)]


def preprocess_for_model(img_bgr, disease="retina"):
    """Apply consistent anatomical crop and return (RGB PIL Image, cropped BGR)."""
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    elif img_bgr.shape[2] == 4:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR)
    cropped = crop_fundus_circle(img_bgr) if disease == "retina" else crop_brain_bbox(img_bgr)
    return Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)), cropped


def enhance_retina(img_bgr, size=256):
    """Green-channel denoising + CLAHE contrast enhancement for Retina fundus images."""
    color = cv2.resize(img_bgr, (size, size))
    green = color[:, :, 1] if color.ndim == 3 else color
    smoothed = cv2.bilateralFilter(cv2.medianBlur(green, 3), 5, 30, 30)
    return cv2.createCLAHE(clipLimit=2.0).apply(smoothed)


def enhance_brain(img_bgr, size=256):
    """Grayscale denoising + CLAHE contrast enhancement for Brain MRI scans."""
    resized = cv2.resize(img_bgr, (size, size))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized
    smoothed = cv2.bilateralFilter(cv2.medianBlur(gray, 3), 7, 35, 35)
    return cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(smoothed)


def check_image_quality(img_bgr):
    """Return list of basic image quality warnings (resolution, exposure, blur)."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_val = float(gray.mean())
    issues = []
    if min(h, w) < 100:
        issues.append(f"Low resolution ({w}x{h}px) — results may be less reliable.")
    if mean_val < 15:
        issues.append("Image appears extremely dark.")
    elif mean_val > 240:
        issues.append("Image appears overexposed / mostly white.")
    if lap_var < 15:
        issues.append("Image appears very blurry.")
    return {"issues": issues}
