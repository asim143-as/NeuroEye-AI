"""Lab 12 (Introduction to OpenCV) + Lab 13 (Image Smoothing and Template
Matching): retina analysis for Diabetic Retinopathy and Glaucoma.

Steps: green channel -> median + bilateral smoothing -> CLAHE ->
blood vessels (adaptive threshold) -> red dots and exudates (morphology +
contours) -> optic disc (template matching) -> cup-to-disc ratio -> Canny.
"""
import cv2
import numpy as np

SIZE = 256


def to_grayscale(image):
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def _kernel(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def retina_mask(gray):
    """Binary mask of the retina; eroded so the black border is ignored."""
    _, mask = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
    return cv2.erode(mask, _kernel(15))


def make_disc_template(radius=24):
    """Bright circle on a darker background = optic disc pattern."""
    template = np.full((radius * 3, radius * 3), 80, np.uint8)
    cv2.circle(template, (radius * 3 // 2,) * 2, radius, 190, -1)
    return cv2.GaussianBlur(template, (7, 7), 0)


def template_match(image, template=None):
    """Lab 13: locate the optic disc. Returns (score, box, annotated)."""
    gray = to_grayscale(image)
    template = make_disc_template() if template is None else template
    result = cv2.matchTemplate(cv2.GaussianBlur(gray, (9, 9), 0), template,
                               cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(result)
    h, w = template.shape
    annotated = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return float(score), (int(x), int(y), int(w), int(h)), annotated


def _blobs(binary, min_area, max_area):
    """Contours that are small and roughly round (lesions, not vessels)."""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for c in contours:
        area = cv2.contourArea(c)
        (_, _), radius = cv2.minEnclosingCircle(c)
        if min_area <= area <= max_area and area / (np.pi * radius ** 2 + 1e-9) > 0.55:
            found.append(c)
    return found


def analyze_retina(image):
    """Run the full OpenCV analysis. Returns stage images and measurements."""
    color = cv2.resize(image, (SIZE, SIZE))
    if color.ndim == 2:
        color = cv2.cvtColor(color, cv2.COLOR_GRAY2BGR)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    mask = retina_mask(gray)
    green = color[:, :, 1]                       # best contrast for lesions
    smoothed = cv2.bilateralFilter(cv2.medianBlur(green, 3), 5, 30, 30)
    enhanced = cv2.createCLAHE(clipLimit=2.0).apply(smoothed)

    # blood vessels: locally dark pixels
    vessels = cv2.adaptiveThreshold(smoothed, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                    cv2.THRESH_BINARY_INV, 15, 6)
    vessels = cv2.bitwise_and(vessels, mask)

    # optic disc by template matching (red channel: vessels are faint there)
    score, (x, y, w, h), _ = template_match(color[:, :, 2])
    center = (x + w // 2, y + h // 2)
    disc_area = np.zeros_like(gray)
    cv2.circle(disc_area, center, 34, 255, -1)
    search = cv2.bitwise_and(mask, cv2.bitwise_not(disc_area))

    # exudates: small bright spots (top-hat); red dots: small dark spots (black-hat)
    tophat = cv2.morphologyEx(smoothed, cv2.MORPH_TOPHAT, _kernel(15))
    blackhat = cv2.morphologyEx(smoothed, cv2.MORPH_BLACKHAT, _kernel(9))
    _, bright = cv2.threshold(tophat, 35, 255, cv2.THRESH_BINARY)
    _, dark = cv2.threshold(blackhat, 22, 255, cv2.THRESH_BINARY)
    # small opening removes thin noise; the shape test below rejects vessels
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, _kernel(3))
    exudates = _blobs(cv2.bitwise_and(bright, search), 6, 200)
    red_dots = _blobs(cv2.bitwise_and(dark, search), 8, 80)

    # optic cup vs disc: threshold inside the disc area
    disc_pixels = cv2.bitwise_and(cv2.medianBlur(green, 5), disc_area)
    disc_bin = cv2.threshold(disc_pixels, 140, 255, cv2.THRESH_BINARY)[1]
    cup_bin = cv2.threshold(disc_pixels, 210, 255, cv2.THRESH_BINARY)[1]
    disc_px, cup_px = cv2.countNonZero(disc_bin), cv2.countNonZero(cup_bin)
    cdr = float(np.sqrt(cup_px / disc_px)) if disc_px else 0.0

    annotated = color.copy()
    cv2.drawContours(annotated, exudates, -1, (255, 255, 255), 2)
    cv2.drawContours(annotated, red_dots, -1, (255, 0, 0), 1)
    edges = cv2.Canny(cv2.bitwise_or(disc_bin, cup_bin // 2), 50, 100)
    annotated[edges > 0] = (0, 255, 0)

    retina_px = max(cv2.countNonZero(mask), 1)
    return {
        "stages": {"original": color, "grayscale": gray, "resized": color,
                   "green": green, "smoothed": smoothed, "enhanced": enhanced,
                   "vessels": vessels},
        "annotated": annotated, "disc_score": score, "mask": mask,
        "measurements": {
            "exudates": len(exudates), "red_dots": len(red_dots),
            "cup_disc_ratio": round(cdr, 3),
            "vessel_density": round(cv2.countNonZero(vessels) / retina_px, 4)},
    }


def preprocess(image):
    """Full preprocessing pipeline. Returns dict of stage images."""
    return analyze_retina(image)["stages"]


def image_properties(image):
    """Lab 12: basic image properties."""
    h, w = image.shape[:2]
    return {"width": int(w), "height": int(h),
            "channels": 1 if image.ndim == 2 else int(image.shape[2]),
            "mean_intensity": round(float(np.mean(image)), 2),
            "std_intensity": round(float(np.std(image)), 2)}


def extract_features(image):
    """Lab 02: NumPy feature vector (OpenCV measurements + histogram)."""
    result = analyze_retina(image)
    m, green, mask = result["measurements"], result["stages"]["green"], result["mask"]
    hist = cv2.calcHist([green], [0], mask, [16], [0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-9)
    pixels = green[mask > 0] if mask.any() else green.ravel()
    features = [m["exudates"] / 10, m["red_dots"] / 10, m["cup_disc_ratio"],
                m["vessel_density"], pixels.mean() / 255, pixels.std() / 255]
    return np.array(features + list(hist), dtype=np.float64)


FEATURE_NAMES = (["exudates", "red_dots", "cup_disc_ratio", "vessel_density",
                  "green_mean", "green_std"] + [f"hist_{i}" for i in range(16)])
