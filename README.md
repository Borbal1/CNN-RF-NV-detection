# NV-Center Detection with CNN & Random Forest

Automated detection and classification of Nitrogen-Vacancy (NV) centers in diamond confocal microscopy scans, developed for my **TU Delft Applied Physics Bachelor End Project (BEP)** (*"CNN + Random Forest Detection of Single NV Centers in Diamond Using Photon-Flux Scans"*).

📄 **[Read the Full BSc Thesis (PDF)](docs/Boris_Malipaard_BEP_Thesis.pdf)**

This repository combines **Laplacian-of-Gaussian (LoG) blob detection**, a **Convolutional Neural Network (CNN)** feature extractor, and a **Random Forest (RF)** classification head — along with a **synthetic dataset proof of concept**, **10-seed benchmarking** against Logistic Regression, and **Grad-CAM + t-SNE** interpretability tools.

---

## Key Results

| Metric / Experiment | Result |
|---|---|
| **Real photon-flux dataset** (450 snippets augmented to 10,000; 10 random splits) | **0.75 ± 0.06 precision** (**+45% gain** over Logistic Regression) |
| **Synthetic proof-of-concept dataset** | **95% classification accuracy** |
| **Training speed** (AMD Ryzen 3 5400U CPU) | **~30 seconds** to convergence |
| **Inference latency** | **57 ms** per classification |

---

## Pipeline Overview

```
Raw Confocal Scan (.h5)
   │
   ▼
Background Subtraction & High-Pass Filtering (Gaussian subtraction)
   │
   ▼
Candidate Proposal via Laplacian-of-Gaussian (LoG) Blob Detection
   │
   ▼
21×21 Patch Extraction ──► CNN Feature Extractor (64-D dense layer)
                                   │
                                   ▼
                        Random Forest Classifier (500 trees)
                                   │
                                   ▼
                 Top-K NV-Center Candidates + Confidence Scores
```

---

## Repository Structure

```text
CNN-RF-NV-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   └── Boris_Malipaard_BEP_Thesis.pdf   # Full BSc thesis report (TU Delft, 2025)
└── src/
    ├── config.py                  # Shared paths, HDF5 keys, and hyperparameters
    ├── data_preparation.py        # Parse RTCS .h5 scans & labels into balanced 21×21 patches
    ├── model.py                   # CNN architecture, offline augmentation & evaluation metrics
    ├── train_and_evaluate.py      # Train CNN + RF head, measure patch latency, plot ROC/PR curves
    ├── benchmark_10_seeds.py      # 10-seed comparison: Logistic Regression vs. CNN vs. CNN+RF
    ├── interpretability.py        # Grad-CAM heatmaps, top filter activations & t-SNE embeddings
    ├── object_detection.py        # Standalone LoG blob detector across scan fields
    ├── full_pipeline.py           # End-to-end inference on a single confocal scan
    └── synthetic/
        ├── data_generation.py     # Synthetic Gaussian NV-center vs. artifact patch generator
        └── train_synthetic.py     # Proof-of-concept CNN trained & plotted on synthetic data
```

---

## Setup

```bash
git clone https://github.com/Borbal1/CNN-RF-NV-detection.git
cd CNN-RF-NV-detection
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## Usage

### 1. Synthetic Proof of Concept (runs out of the box — no lab data required)
```bash
python -m src.synthetic.train_synthetic --output-dir outputs/figures
```

### 2. Prepare Balanced Dataset from Confocal Microscopy Scans (`.h5`)
```bash
python -m src.data_preparation --data-root /path/to/RTCS_DATA --output-dir data
```

### 3. Train & Evaluate CNN + Random Forest Head
Saves trained weights (`cnn_nv_model.keras`, `rf_nv_classifier.joblib`) and ROC/PR plots:
```bash
python -m src.train_and_evaluate --data-dir data --models-dir models --output-dir outputs/figures
```

### 4. Multi-Seed Benchmark (LogReg vs. CNN vs. CNN+RF)
```bash
python -m src.benchmark_10_seeds --data-dir data --seeds 10 --output-dir outputs/figures
```

### 5. Interpretability (Grad-CAM & t-SNE)
```bash
python -m src.interpretability --data-dir data --model-path models/cnn_nv_model.keras --output-dir outputs/figures
```

### 6. End-to-End Inference on a Confocal Scan
```bash
python -m src.full_pipeline --scan-dir /path/to/scan_fields/T1_0 --models-dir models --output-dir outputs/figures
```

---

## Methods Summary

| Component | Details |
|---|---|
| **Preprocessing** | Minimum-background subtraction, min-max rescaling, Gaussian high-pass filtering ($\sigma = 5$) |
| **Candidate Detection** | Laplacian-of-Gaussian (`blob_log`, $\sigma \in (1.5, 2.05)$) extracting $21 \times 21$ patches |
| **Data Augmentation** | Offline horizontal/vertical flips, brightness jitter, and slight zoom up to 10,000 training patches |
| **CNN Backbone** | Two `Conv2D → BatchNorm → ReLU → MaxPool → Dropout(0.2)` blocks (16 & 32 filters) + 64-unit dense embedding |
| **Hybrid Head** | 500-tree `RandomForestClassifier` fit on frozen 64-D `dense_features` representations |
| **Evaluation** | 80/10/10 stratified split across 10 random seeds; Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, single-patch latency |
| **Interpretability** | First-layer Grad-CAM overlays, top-5 filter activation maps, and 2D t-SNE embeddings of dense features |

---

## Author

**Boris Malipaard** — BSc Applied Physics (Faculty of Applied Sciences / TNW), Delft University of Technology (TU Delft), 2025.  
Supervised by **Ryoichi Ishihara** (with TAs Nikolaj Nitzche & Dylan Aliberti).
