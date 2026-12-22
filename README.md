# MedSight v2 — Dual-Disease AI Medical Image Analysis Assistant

**Programming for AI (AIC270) — Lab Project**  
COMSATS University Islamabad, Attock Campus

MedSight v2 upgrades the original course project with **real PyTorch deep learning models**
trained on real medical imaging datasets — alongside all original AIC270 lab modules
(Lab 01–13).

> **Medical Disclaimer:** MedSight is for educational and research demonstration only.
> It is not a certified medical device and must not be used for clinical diagnosis or treatment.

---

## Real Trained Deep Learning Models (PyTorch Transfer Learning)

When you upload your own image or click a real test sample in the web app, MedSight uses
real **PyTorch ResNet18** transfer-learning models (NOT the synthetic circle demo):

| Disease Module | Dataset (Hugging Face) | Classes (4 each) | Features |
|----------------|------------------------|------------------|----------|
| **Retina / Eye Disease** | `nks9/NKS_EYE_DISEASE_CLASSIFICATION` (4,217 fundus images) | Cataract, Diabetic Retinopathy, Glaucoma, Normal | Fundus border auto-crop, Grad-CAM heatmap, OpenCV green/CLAHE/vessel previews |
| **Brain Tumor MRI** | `Hemg/Brain-Tumor-MRI-Dataset` (7,023 MRI scans) | Glioma, Meningioma, No Tumor, Pituitary | Skull tight crop, Grad-CAM heatmap, OpenCV denoised/CLAHE/bright-region previews |

### Built-In Safety & Real-World Robustness
- **Consistent anatomical cropping** (`medsight/image_utils.py`): used identically during both training and inference so photos with black borders or different aspect ratios work accurately.
- **Auto-Detect Modality Mode**: automatically detects whether an uploaded scan is a **Retina Fundus** photo or a **Brain MRI** scan, and warns if the uploaded image doesn't match the selected tab or looks unrelated (e.g., selfie/screenshot).
- **Grad-CAM Explainability**: overlays a heatmap showing which anatomical region drove the neural network's prediction.
- **Image Quality & Uncertainty Checks**: flags blurry, tiny, dark, overexposed, or low-confidence predictions.

---

## Setup & Running (Windows PowerShell)

```powershell
pip install -r requirements.txt
```

### 1. Start the Web Application (Recommended)
```powershell
python app.py
```
Open **http://127.0.0.1:5000** in your browser.
- Choose **Auto-Detect**, **Retina / Eye Disease**, or **Brain Tumor MRI**.
- Drag & drop your own medical image or click any **real held-out test sample**.
- View the prediction, confidence bars, **Grad-CAM heatmap**, OpenCV preprocessing stages, and risk/educational notes.

### 2. Re-download Datasets & Re-train Models (Optional)
Pre-trained weights are saved in `models/retina_model.pt` and `models/brain_model.pt`.
To re-download datasets and train from scratch:
```powershell
python -u prepare_datasets.py
python -u train_models.py --disease brain
python -u train_models.py --disease retina
```

### 3. Run the CLI Lab Pipeline & Tests
```powershell
python main.py          # original AIC270 lab pipeline (synthetic data)
python -m pytest tests/ -v
```

---

## Project Structure

```
medsight/
├── app.py                     Flask web app (dual-disease real models + lab dashboard)
├── prepare_datasets.py        Streaming Hugging Face downloader & stratified splitter
├── train_models.py            PyTorch 2-stage transfer-learning trainer + evaluation charts
├── main.py                    Original AIC270 CLI pipeline (synthetic labs)
├── models/
│   ├── retina_model.pt        Trained Retina ResNet18 checkpoint
│   ├── retina_metrics.json    Held-out Retina test metrics & confusion matrix
│   ├── brain_model.pt         Trained Brain MRI ResNet18 checkpoint
│   └── brain_metrics.json     Held-out Brain MRI test metrics & confusion matrix
├── medsight/
│   ├── real_models.py         PyTorch inference, Grad-CAM, modality auto-detect, clinical info
│   ├── image_utils.py         Anatomical cropping, Brain MRI OpenCV pipeline, quality checks
│   ├── pipeline.py            Shared routing (real uploads vs synthetic lab samples)
│   ├── preprocessing.py       Lab 12 + 13 (OpenCV retina pipeline)
│   ├── dataset.py             Lab 02 + 12 (synthetic retina demo dataset)
│   ├── classifier.py          Synthetic NumPy softmax classifier
│   ├── optimization.py        Lab 05 (SA) + Lab 06 (GA) + Lab 07 (Robot GA)
│   ├── patients.py            Lab 01 + 03 (records, primes, hereditary risk)
│   ├── geography_puzzle.py    Lab 04 (nearest clinic, appointment solver)
│   ├── sentiment.py           Lab 11 (feedback sentiment analysis)
│   └── model_keras.py         Optional legacy Keras module
├── templates/index.html       Dual-disease dashboard UI
├── static/
│   ├── app.js                 Mode tabs, drag-drop upload, Grad-CAM & metrics rendering
│   ├── style.css              Modern responsive medical UI
│   └── samples/               Held-out real test samples (retina/ and brain/)
├── results/                   Confusion matrices, training curves, lab charts, reports
└── tests/
    ├── test_medsight.py       Original 10 lab tests
    └── test_v2_models.py      9 tests for v2 real-disease pipeline
```

---

## AIC270 Lab Topic Mapping (Preserved)

| Lab | Topic | Module |
|-----|-------|--------|
| Lab 01 | Python data structures & functions | `medsight/patients.py` |
| Lab 02 | NumPy | `medsight/dataset.py`, `preprocessing.py` |
| Lab 03 | Logical programming (primes, family tree) | `medsight/patients.py` |
| Lab 04 | Geography & constraint puzzle solver | `medsight/geography_puzzle.py` |
| Lab 05 | Simulated Annealing | `medsight/optimization.py` |
| Lab 06 | Genetic Algorithm (feature selection) | `medsight/optimization.py` |
| Lab 07 | Robot controller using GA | `medsight/optimization.py` |
| Lab 08–10 | Neural networks / Medical image classification | `train_models.py`, `medsight/real_models.py` (PyTorch) + `model_keras.py` / `classifier.py` |
| Lab 11 | Sentiment classification | `medsight/sentiment.py` |
| Lab 12 | OpenCV basics | `medsight/preprocessing.py`, `medsight/image_utils.py` |
| Lab 13 | Smoothing & template matching | `medsight/preprocessing.py` |
