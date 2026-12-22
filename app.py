"""MedSight — Clean, simple AI Medical Image Analyzer (Retina + Brain MRI).

Run:  python app.py   ->   http://127.0.0.1:5000
Educational project — not a certified medical device.
"""
import base64
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory

from medsight import real_models

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
SAMPLES_DIR = os.path.join(ROOT, "static", "samples")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024


def img_to_data_url(image):
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buffer).decode()


def _load_real_samples():
    out = {}
    for disease, cfg in real_models.DISEASE_CONFIG.items():
        items = []
        d_dir = os.path.join(SAMPLES_DIR, disease)
        if os.path.isdir(d_dir):
            for cls_key in cfg["classes"]:
                fname = f"{cls_key}.jpg"
                if os.path.exists(os.path.join(d_dir, fname)):
                    items.append({
                        "disease": disease,
                        "key": cls_key,
                        "label": cfg["display_names"].get(cls_key, cls_key),
                        "url": f"/static/samples/{disease}/{fname}",
                    })
        out[disease] = items
    return out


def _models_summary():
    summary = {}
    for disease, cfg in real_models.DISEASE_CONFIG.items():
        avail = real_models.is_available(disease)
        meta = real_models.get_metadata(disease) if avail else None
        counts = (meta or {}).get("counts", {})
        total_images = sum(counts.values()) if counts else 0
        summary[disease] = {
            "available": avail,
            "title": cfg["title"],
            "short_title": cfg["short_title"],
            "modality": cfg["modality"],
            "arch": (meta or {}).get("arch", "resnet18").upper(),
            "input_size": (meta or {}).get("input_size", 224),
            "accuracy": round(meta["test_accuracy"] * 100, 2) if meta else None,
            "macro_f1": round(meta["test_macro_f1"] * 100, 2) if meta else None,
            "counts": counts,
            "total_images": total_images,
            "classes": [cfg["display_names"].get(c, c) for c in cfg["classes"]],
            "per_class": (meta or {}).get("per_class", {}),
            "cm_chart": (meta or {}).get("charts", {}).get("confusion_matrix"),
        }
    return summary


@app.route("/")
def index():
    return render_template(
        "index.html",
        models=_models_summary(),
        samples=_load_real_samples(),
    )


@app.route("/results/<path:filename>")
def results_file(filename):
    return send_from_directory(RESULTS, filename)


@app.route("/api/models")
def api_models():
    return jsonify(_models_summary())


@app.route("/api/classify", methods=["POST"])
def api_classify():
    """Process an uploaded medical image (or test sample) and return prediction + visuals."""
    disease = "auto"
    image = None

    if "image" in request.files and request.files["image"].filename:
        data = np.frombuffer(request.files["image"].read(), np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            return jsonify({"error": "Invalid image file. Please upload a JPG or PNG."}), 400
        disease = (request.form.get("disease") or "auto").strip().lower()
    elif request.is_json:
        payload = request.get_json(silent=True) or {}
        if payload.get("real_sample") and payload.get("disease"):
            disease = str(payload["disease"]).strip().lower()
            sample_key = os.path.basename(str(payload["real_sample"]).strip())
            fpath = os.path.join(SAMPLES_DIR, disease, f"{sample_key}.jpg")
            if not os.path.exists(fpath):
                return jsonify({"error": "Sample image not found."}), 404
            image = cv2.imread(fpath, cv2.IMREAD_COLOR)
        else:
            return jsonify({"error": "Upload an image or select a sample."}), 400
    else:
        return jsonify({"error": "Upload an image or select a sample."}), 400

    try:
        result = real_models.predict_image(image, disease=disease)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify({
        "disease_key": result["disease_key"],
        "disease_title": result["disease_title"],
        "prediction": result["prediction"],
        "confidence": result["confidence"],
        "probabilities": result["probabilities"],
        "info": result["info"],
        "warnings": result["warnings"],
        "model_used": result["model_used"],
        "original": img_to_data_url(result["cropped_original"]),
        "gradcam": img_to_data_url(result["gradcam"]),
        "enhanced": img_to_data_url(result["previews"]["enhanced"]),
        "enhanced_label": result["preview_labels"]["enhanced"],
    })


@app.route("/api/health")
def health():
    return jsonify({
        "app": "MedSight",
        "status": "ok",
        "real_models": real_models.available_diseases(),
    })


if __name__ == "__main__":
    for d in real_models.available_diseases():
        real_models.get_metadata(d)
    app.run(host="127.0.0.1", port=5000, debug=False)
