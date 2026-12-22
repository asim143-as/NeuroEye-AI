"""Tests for MedSight v2 real multi-disease modules (Retina + Brain MRI)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from medsight.image_utils import (
    analyze_brain_mri,
    check_image_quality,
    crop_brain_bbox,
    crop_fundus_circle,
    preprocess_for_model,
)
from medsight.real_models import DISEASE_CONFIG, build_backbone, detect_modality


def _fake_fundus_with_borders():
    img = np.zeros((300, 420, 3), dtype=np.uint8)
    import cv2
    cv2.circle(img, (210, 150), 115, (40, 95, 195), -1)
    cv2.circle(img, (250, 140), 18, (110, 200, 240), -1)
    return img


def _fake_brain_mri_with_padding():
    img = np.zeros((300, 360, 3), dtype=np.uint8)
    import cv2
    cv2.ellipse(img, (180, 150), (75, 95), 0, 0, 360, (130, 130, 130), -1)
    cv2.circle(img, (200, 130), 16, (235, 235, 235), -1)
    return img


def test_crop_fundus_removes_black_borders():
    img = _fake_fundus_with_borders()
    cropped = crop_fundus_circle(img)
    assert cropped.shape[1] < img.shape[1]
    assert cropped.shape[0] < img.shape[0]
    assert cropped.shape[0] > 180 and cropped.shape[1] > 180


def test_crop_brain_trims_padding():
    img = _fake_brain_mri_with_padding()
    cropped = crop_brain_bbox(img)
    assert cropped.shape[1] < img.shape[1]
    assert cropped.shape[0] < img.shape[0]


def test_modality_detector():
    fundus = _fake_fundus_with_borders()
    brain = _fake_brain_mri_with_padding()
    assert detect_modality(fundus)["modality"] == "retina"
    assert detect_modality(brain)["modality"] == "brain"


def test_analyze_brain_mri_outputs():
    brain = _fake_brain_mri_with_padding()
    res = analyze_brain_mri(brain)
    assert set(res["stages"].keys()) >= {"original", "grayscale", "smoothed", "enhanced", "mask"}
    assert res["annotated"].shape == (256, 256, 3)
    assert "candidate_regions" in res["measurements"]


def test_image_quality_flags_dark_and_small():
    tiny_dark = np.zeros((40, 40, 3), dtype=np.uint8)
    q = check_image_quality(tiny_dark)
    assert len(q["issues"]) >= 2


def test_preprocess_for_model_returns_rgb_pil():
    pil_img, bgr = preprocess_for_model(_fake_fundus_with_borders(), disease="retina")
    assert pil_img.mode == "RGB"
    assert bgr.ndim == 3


def test_backbone_forward_shape():
    import torch
    model, layer = build_backbone("resnet18", num_classes=4, pretrained=False)
    assert layer is not None
    out = model(torch.zeros(1, 3, 224, 224))
    assert out.shape == (1, 4)


def test_disease_config_integrity():
    assert set(DISEASE_CONFIG.keys()) == {"retina", "brain"}
    for key, cfg in DISEASE_CONFIG.items():
        assert len(cfg["classes"]) == 4
        for cls_name in cfg["classes"]:
            assert cls_name in cfg["display_names"]
            assert cls_name in cfg["info"]


def test_api_models_endpoint():
    from app import app
    client = app.test_client()
    res = client.get("/api/models")
    assert res.status_code == 200
    data = res.get_json()
    assert "retina" in data and "brain" in data
