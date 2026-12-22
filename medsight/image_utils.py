"""Shared preprocessing utilities used identically at BOTH training and inference time.

Crucial for real-world user uploads:
- Retina fundus photos often have large black borders or different aspect ratios.
- Brain MRI scans often have uneven black padding around the skull.
Cropping tightly to the anatomy before resizing makes predictions far more robust
to photos downloaded from the internet or taken from different devices.
"""
import cv2
import numpy as np
from PIL import Image


def crop_fundus_circle(img_bgr, tol=10):
    """Trim black background margins around a retinal fundus image."""
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    mask = gray > tol
    if mask.mean() < 0.05 or mask.mean() > 0.98:
        return img_bgr
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    h, w = rmax - rmin + 1, cmax - cmin + 1
    if h < 0.25 * img_bgr.shape[0] or w < 0.25 * img_bgr.shape[1]:
        return img_bgr
    return img_bgr[rmin:rmax + 1, cmin:cmax + 1]


def crop_brain_bbox(img_bgr, tol=12):
    """Trim outer black padding around a brain MRI scan."""
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    mask = blur > tol
    if mask.mean() < 0.05 or mask.mean() > 0.98:
        return img_bgr
    contours, _ = cv2.findContours(mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img_bgr
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    if h < 0.25 * img_bgr.shape[0] or w < 0.25 * img_bgr.shape[1]:
        return img_bgr
    pad = max(4, int(0.03 * max(w, h)))
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(img_bgr.shape[1], x + w + pad)
    y1 = min(img_bgr.shape[0], y + h + pad)
    return img_bgr[y0:y1, x0:x1]


def preprocess_for_model(img_bgr, disease="retina"):
    """Apply consistent anatomical crop and return RGB PIL Image for torchvision transforms."""
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    elif img_bgr.shape[2] == 4:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR)
    if disease == "retina":
        cropped = crop_fundus_circle(img_bgr)
    elif disease == "brain":
        cropped = crop_brain_bbox(img_bgr)
    else:
        cropped = img_bgr
    rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb), cropped


def analyze_brain_mri(img_bgr, size=256):
    """OpenCV preprocessing & visualization stages for a Brain MRI scan."""
    color = cv2.resize(img_bgr, (size, size))
    if color.ndim == 2:
        color = cv2.cvtColor(color, cv2.COLOR_GRAY2BGR)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(cv2.medianBlur(gray, 3), 7, 35, 35)
    enhanced = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(denoised)

    # Skull/brain foreground mask
    _, brain_mask = cv2.threshold(denoised, 18, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    brain_mask = cv2.morphologyEx(brain_mask, cv2.MORPH_CLOSE, kernel)

    # High-intensity candidate regions (bright MRI regions often correlate with tumor/edema)
    brain_pixels = enhanced[brain_mask > 0]
    thresh_val = int(np.percentile(brain_pixels, 90)) if brain_pixels.size > 100 else 180
    _, bright = cv2.threshold(enhanced, thresh_val, 255, cv2.THRESH_BINARY)
    bright = cv2.bitwise_and(bright, brain_mask)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    edges = cv2.Canny(denoised, 50, 140)
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    large_contours = [c for c in contours if cv2.contourArea(c) >= 60]

    annotated = color.copy()
    cv2.drawContours(annotated, large_contours, -1, (0, 220, 255), 2)
    annotated[edges > 0] = (40, 255, 120)

    brain_px = max(int(cv2.countNonZero(brain_mask)), 1)
    bright_area_ratio = round(float(sum(cv2.contourArea(c) for c in large_contours) / brain_px), 4)
    mean_intensity = round(float(brain_pixels.mean()) if brain_pixels.size else float(gray.mean()), 2)
    contrast_std = round(float(brain_pixels.std()) if brain_pixels.size else float(gray.std()), 2)

    return {
        "stages": {
            "original": color,
            "grayscale": gray,
            "smoothed": denoised,
            "enhanced": enhanced,
            "mask": bright,
        },
        "annotated": annotated,
        "measurements": {
            "candidate_regions": len(large_contours),
            "bright_area_ratio": bright_area_ratio,
            "mean_intensity": mean_intensity,
            "contrast_std": contrast_std,
        },
    }


def check_image_quality(img_bgr):
    """Basic quality diagnostics (resolution, sharpness, exposure, color saturation)."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV) if img_bgr.ndim == 3 else None
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_val = float(gray.mean())
    sat_mean = float(hsv[:, :, 1].mean()) if hsv is not None else 0.0
    issues = []
    if min(h, w) < 100:
        issues.append(f"Low resolution ({w}x{h}px) — results may be less reliable.")
    if mean_val < 15:
        issues.append("Image appears extremely dark.")
    elif mean_val > 240:
        issues.append("Image appears overexposed / mostly white.")
    if lap_var < 15:
        issues.append("Image appears very blurry.")
    return {
        "width": int(w),
        "height": int(h),
        "sharpness": round(lap_var, 1),
        "brightness": round(mean_val, 1),
        "saturation": round(sat_mean, 1),
        "issues": issues,
    }
