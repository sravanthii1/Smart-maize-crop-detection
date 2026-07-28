# 🌽 Maize Crop Disease Detection

A web-based application that uses a Convolutional Neural Network (CNN) to detect diseases in maize (corn) leaf images and provide actionable treatment recommendations.

---

## Overview

Upload a photo of a maize leaf and the app will:

- Verify that the image actually shows a maize leaf (rejects irrelevant images)
- Classify the leaf into one of four categories
- Assess the **stage** of the disease (Early, Mid, or Late)
- Recommend specific **fungicides** with dosage and safety instructions
- Provide **monthly water guidance** for crop care

---

## Detected Diseases

| Label | Description |
|---|---|
| **Blight** | Fungal/bacterial infection causing large lesions and leaf die-off |
| **Common Rust** | Fungal disease producing orange-brown pustules on leaf surfaces |
| **Grey Leaf Spot** | Fungal disease causing rectangular grey/tan lesions |
| **Healthy** | No disease detected; preventive care tips provided |

---

## Project Structure

```
maize-disease-detection/
│
├── app.py                  # Flask backend — prediction logic & routes
├── train.py                # CNN training script
├── verify_images.py        # Dataset integrity checker
├── maize_model.h5          # Trained Keras model
├── labels.txt              # Class label definitions
│
├── templates/
│   ├── index.html          # Upload form
│   └── results.html        # Prediction results page
│
├── static/
│   └── style.css           # Frontend styling
│
├── data/                   # Training dataset (not included)
│   ├── Blight/
│   ├── Common_Rust/
│   ├── Gray_Leaf_Spot/
│   └── Healthy/
│
└── uploads/                # Temp folder for user-uploaded images (auto-created)
```

---

## Requirements

- Python 3.8+
- TensorFlow 2.x
- Flask
- OpenCV (`cv2`)
- Pillow
- NumPy
- scikit-learn
- seaborn

Install all dependencies:

```bash
pip install tensorflow flask opencv-python pillow numpy scikit-learn seaborn
```

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/maize-disease-detection.git
cd maize-disease-detection
```

### 2. Add your dataset (for training)

Organize your dataset under a `data/` folder with one sub-folder per class:

```
data/
├── Blight/
├── Common_Rust/
├── Gray_Leaf_Spot/
└── Healthy/
```

You can source images from [PlantVillage on Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset).

### 3. Verify your dataset

```bash
python verify_images.py
```

This checks for corrupted or unreadable images before training.

### 4. Train the model

```bash
python train.py
```

This will train the CNN and save the best model as `maize_model.h5`. Training features include:

- Data augmentation (flips, rotation, zoom)
- Batch normalisation and Dropout to prevent overfitting
- EarlyStopping with `patience=7`
- Automatic best-checkpoint saving

### 5. Run the web app

```bash
python app.py
```

Then open your browser at `http://127.0.0.1:5000`.

---

## How It Works

### Prediction Pipeline

```
Upload image
     │
     ▼
Feature extraction (MobileNetV2)
     │
     ▼
Cosine similarity check against training images
     │
  Similar?──── No ──▶ Reject: "Not a maize leaf"
     │
    Yes
     │
     ▼
CNN disease classification
     │
  Confidence ≥ 60%? ── No ──▶ Fall back to similarity winner
     │
    Yes
     │
     ▼
Disease stage analysis (Early / Mid / Late)
     │
     ▼
Display results + treatment recommendations
```

### Non-Maize Rejection

Before running the disease model, the app compares the uploaded image to training samples using **cosine similarity** on MobileNetV2 features. Images that don't resemble maize leaves are rejected outright — preventing nonsensical predictions on unrelated photos.

### Confidence Thresholds

| Parameter | Value | Purpose |
|---|---|---|
| `CONFIDENCE_THRESHOLD` | 0.60 | Minimum softmax confidence to trust the CNN |
| `COSINE_THRESHOLD` | 0.75 | Similarity score to accept as maize |
| `NON_MAIZE_REJECT_THRESHOLD` | 0.50 | Hard floor — below this, image is rejected |

---

## Treatment Recommendations

For each detected disease, the app provides:

- **Fungicide name, type, and dosage** (per litre and per hectare)
- **Application instructions** (timing, mixing, spray technique)
- **Safety precautions** (PPE, pre-harvest intervals)
- **Cost estimates**

Supported fungicides include Mancozeb, Azoxystrobin, Propiconazole, Tebuconazole, Chlorothalonil, Boscalid, Myclobutanil, and Pyraclostrobin.

---

## Monthly Water Guidance

The app includes month-by-month irrigation guidance covering recommended water levels (mm), watering frequency, and soil moisture targets across the full growing cycle.

---

## Model Architecture

```
Input (128×128×3)
  → Data Augmentation
  → Rescaling (÷255)
  → Conv2D(32) + BatchNorm + MaxPool
  → Conv2D(64) + BatchNorm + MaxPool
  → Conv2D(128) + BatchNorm + MaxPool
  → Flatten
  → Dense(256) + BatchNorm + Dropout(0.5)
  → Dense(4, softmax)
```

- **Optimiser:** Adam
- **Loss:** Sparse Categorical Crossentropy
- **Input size:** 128 × 128
- **Output classes:** 4

---

## Accepted Image Formats

`PNG`, `JPG`, `JPEG`

---

## Notes

- The `data/` folder and trained `maize_model.h5` are **not included** in this repository. You must supply your own dataset and run `train.py` to generate the model, or place a pre-trained `maize_model.h5` in the project root.
- The app falls back to cosine similarity ranking if the model file is missing or prediction confidence is too low.
- Cost estimates in treatment guidance are approximate and based on Indian market prices (₹).

---

## License

This project is intended for educational and research use. See `LICENSE` for details.
