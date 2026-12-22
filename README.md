# NeuroEye AI (MedSight) — Dual-Disease Medical Image Analyzer

**Programming for AI (AIC270) — Project**  
Fine-tuned **PyTorch ResNet18** web application with **OpenCV preprocessing** and **Grad-CAM** explainability for:
- **Retina / Eye Disease** (`4 classes`: Cataract, Diabetic Retinopathy, Glaucoma, Normal) — **88.86%** test accuracy (`4,217` images)
- **Brain Tumor MRI** (`4 classes`: Glioma, Meningioma, No Tumor, Pituitary) — **97.25%** test accuracy (`7,023` images)

> **Disclaimer:** Educational project only — not a medical device and not for clinical diagnosis.

## Dataset Structure (Manually Downloaded)
Place your downloaded dataset images in `ImageFolder` format:

```text
data/
├── retina/{train,val,test}/{cataract,diabetic_retinopathy,glaucoma,normal}/*.jpg
└── brain/{train,val,test}/{glioma,meningioma,notumor,pituitary}/*.jpg
```

## How to Run

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Run the Web App
Double-click `run_app.bat` or run:
```powershell
python app.py
```
Open **http://127.0.0.1:5000**

### 3. Re-train Models & Generate Graphs (Optional)
```powershell
python train_models.py --disease retina
python train_models.py --disease brain
```
Saves trained weights in `models/` and confusion matrix / training curve graphs in `results/`.

## Project Files
```text
medsight/
├── app.py                  Flask web server & API
├── train_models.py         PyTorch ResNet18 fine-tuning + graph generation
├── run_app.bat             1-click Windows launcher
├── requirements.txt        Python dependencies
├── VIVA_GUIDE.md           1-page Roman Urdu viva cheat sheet
├── medsight/
│   ├── image_utils.py      OpenCV cropping, CLAHE enhancement, quality check
│   └── real_models.py      Model loading, Auto-Detect & Grad-CAM
├── models/                 Trained .pt models & metrics JSON files
├── results/                Confusion matrices & training curve graphs
├── templates/index.html    Web UI + Model Info & Accuracy section
├── static/                 style.css, app.js & test sample images
└── tests/                  Unit tests (test_v2_models.py)
```
