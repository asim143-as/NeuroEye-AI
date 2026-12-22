# MedSight — Kal Ke Viva Ki Asaan Guide (1-Page Cheat Sheet)

## 1. Project Ek Line Mein
**MedSight** ek simple **AI Medical Image Analyzer** web app hai jo **Retina (Eye) fundus photo** aur **Brain MRI scan** ko process karke disease predict karta hai, confidence dikhata hai, aur **Grad-CAM heatmap** se batata hai ke AI ne kis jagah ko dekh kar faisla kiya.

---

## 2. Sirf 4 Main Files (Yahi Yaad Rakhni Hain)

| File | Kaam |
|---|---|
| `app.py` | Flask web server — image receive karta hai, model chalata hai, result aur model info dikhata hai. |
| `medsight/image_utils.py` | **OpenCV Preprocessing** — black border/skull crop karta hai, CLAHE contrast enhance karta hai, aur quality check karta hai. |
| `medsight/real_models.py` | **PyTorch ResNet18** models load karta hai, **Auto-Detect** (Retina vs Brain MRI) karta hai, aur **Grad-CAM heatmap** banata hai. |
| `train_models.py` | Manually downloaded dataset (`data/`) par **transfer learning fine-tuning** karta hai aur **confusion matrix + training graphs** save karta hai. |

---

## 3. Dono Models & Exact Test Results

| Disease | Classes | Total Real Images | Test Accuracy |
|---|---|---|---|
| **Retina / Eye Disease** | Cataract, Diabetic Retinopathy, Glaucoma, Normal | 4,217 | **88.86%** |
| **Brain Tumor MRI** | Glioma, Meningioma, No Tumor, Pituitary | 7,023 | **97.25%** |

---

## 4. Pipeline Flow (Diagram Yaad Rakhein)

```
User Image Upload
   -> OpenCV Crop & Quality Check (image_utils.py)
   -> Auto-Detect Modality: Retina ya Brain MRI (real_models.py)
   -> PyTorch ResNet18 Prediction + Softmax Probabilities
   -> Grad-CAM Heatmap (red/yellow = important region)
   -> Clean Web Result Display
```

---

## 5. Viva Ke Expected Questions & Short Answers

1. **Q: Pehle real photos par galat result kyun aa raha tha?**  
   **A:** Pehle model synthetic OpenCV circles par train tha. Humne real Hugging Face medical datasets download karke **PyTorch ResNet18 transfer learning** se train kiya.

2. **Q: OpenCV kahan use hua hai?**  
   **A:** Black border / skull auto-crop, resizing, grayscale/green channel, denoising (`medianBlur` + `bilateralFilter`), **CLAHE** contrast enhancement, aur image quality check (dark/blur/small image detection).

3. **Q: ResNet18 / Transfer Learning kya hai?**  
   **A:** ImageNet par pehle se trained CNN hai. Humne initial layers freeze rakh kar final layers (`layer4` + `fc`) apne medical datasets par fine-tune kiye — is se kam data/time mein high accuracy milti hai.

4. **Q: Grad-CAM kya hota hai?**  
   **A:** Explainable AI technique hai jo last convolution layer ke gradients use karke heatmap banati hai — red/yellow area batata hai ke model ne image ke kis hissay ko dekh kar prediction di.

5. **Q: Auto-Detect kaise kaam karta hai?**  
   **A:** Image ke color channels aur corners dekh kar: Retina photos warm/red-orange hoti hain, jabke Brain MRI scans grayscale with dark borders hoti hain.

6. **Q: Kya ye real doctors ki jagah use ho sakta hai?**  
   **A:** Nahi — ye **educational project** hai. Clinical diagnosis ke liye qualified doctor/radiologist zaroori hai.
