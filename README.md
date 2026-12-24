# 🗽 NYC Airbnb Price Classifier
### Multi-Class Price Category Classification Using Feedforward Neural Network, XGBoost & Explainable AI (SHAP)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-green.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/XAI-SHAP-red.svg)](https://shap.readthedocs.io/)

<div align="center">
  <img src="https://img.shields.io/badge/Best%20Accuracy%20(14%20Features)-43.88%25-blue" alt="Best Accuracy">
  <img src="https://img.shields.io/badge/Models-2-blue" alt="Models">
  <img src="https://img.shields.io/badge/Classes-3-purple" alt="Classes">
  <img src="https://img.shields.io/badge/Data%20Leakage-Removed-brightgreen" alt="Leakage Removed">
</div>

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Models Architecture](#-models-architecture)
- [Performance Comparison](#-performance-comparison)
- [Confusion Matrix (14 Features)](#-confusion-matrix-14-features)
- [Results & Analysis](#-results--analysis)
- [Key Features](#-key-features)
- [Installation & Usage](#-installation--usage)
- [Live Demo](#-live-demo)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [Future Improvements](#-future-improvements)
- [References](#-references)
- [Contributors](#-contributors)
- [Contact](#-contact)

---

## 🎯 Overview

This project implements a **tabular machine learning and explainable AI web application** to classify nightly rental price categories of Airbnb listings in New York City into three classes: **Budget**, **Mid-Range**, and **Premium**. The system compares a **Feedforward Neural Network (FNN)** against an **XGBoost Classifier** and explains predictions locally and globally using **SHAP (SHapley Additive exPlanations)**.

To ensure a fair and scientifically valid evaluation free from **data leakage**, the final pipeline removes `service fee` from the input features (using **14 active intrinsic features**).

### 🎓 Academic Context
- **Course**: Machine Learning — Final Exam (UAP)
- **Institution**: University of Muhammadiyah Malang
- **Project Type**: Final Assignment (UAP)

### 🌟 Project Highlights
- Two complementary tabular models (**FNN** and **XGBoost**) with unified preprocessing
- Explainable AI (**SHAP**) for both local per-listing reasoning and global feature importance
- Interactive dark-slate workspace with NYC coordinate map and borough/room filters
- Preset scenarios (**Manhattan**, **Brooklyn**) and random dataset sampling (**Acak CSV**)
- Artifact caching (`artifacts/`) for fast startup and reproducible evaluation

---

## 📊 Dataset

### Dataset Information
- **Source**: Kaggle — New York City Airbnb Open Data (`Airbnb_Open_Data.csv` inside `Airbnb_Open_Data.csv.zip`)
- **Total Records**: >100,000 raw tabular rows (filtered to valid positive prices up to $2,000/night)
- **Classes**: 3 balanced quantile-based price tiers (**Budget**, **Mid-Range**, **Premium**)
- **Active Features (14)**:
  - **Categorical (5)**: `neighbourhood group`, `room type`, `instant_bookable`, `cancellation_policy`, `host_identity_verified`
  - **Numerical (9)**: `lat`, `long`, `Construction year`, `minimum nights`, `number of reviews`, `reviews per month`, `review rate number`, `calculated host listings count`, `availability 365`
- **Excluded Feature**: `service fee` (excluded to prevent target leakage because it correlates directly with listing `price`)

---

## 🏗️ Models Architecture

### 1️⃣ Feedforward Neural Network (FNN)
```text
Input (Encoded Tabular Features)
    ↓
Dense(128, ReLU) → BatchNorm → Dropout(0.3)
    ↓
Dense(64, ReLU) → BatchNorm → Dropout(0.2)
    ↓
Dense(32, ReLU)
    ↓
Dense(3, Softmax)
```
- **Optimizer**: Adam (`lr=1e-3`)
- **Loss**: `sparse_categorical_crossentropy`
- **Batch Size**: 256 (up to 25 epochs with `EarlyStopping` on validation loss)

### 2️⃣ XGBoost Classifier
```text
Input (Encoded Tabular Features)
    ↓
Gradient Boosted Decision Trees (multi:softprob)
    ↓
Class Probabilities (Budget, Mid-Range, Premium)
```
- **Hyperparameters**: `n_estimators=250`, `max_depth=6`, `learning_rate=0.08`, `subsample=0.85`, `colsample_bytree=0.85`
- **Explainability**: Integrated with `shap.TreeExplainer` for fast local and global feature attribution

---

## 📊 Performance Comparison

### 🏆 Final Benchmark (14 Features — Leakage-Free)

| Model | Accuracy | Macro F1 | Precision | Recall |
|-------|----------|----------|-----------|--------|
| **XGBoost Classifier** | **43.88% (0.4388)** | **0.4388** | **0.4389** | **0.4388** |
| **Feedforward Neural Network (FNN)** | 33.66% (0.3366) | 0.3349 | 0.3370 | 0.3366 |

### 🔬 Ablation Study: Impact of Removing `service fee`

| Experiment Setup | FNN Accuracy | XGBoost Accuracy | XGB Macro F1 | Status |
|------------------|--------------|------------------|--------------|--------|
| **14 Features (without `service fee`)** | **33.66%** | **43.88%** | **0.439** | **Final Model (Clean)** |
| 15 Features (with `service fee`) | 99.20% | 99.60% | 0.996 | Ablation Reference (Data Leakage) |

---

## 🎯 Confusion Matrix (14 Features)

### Feedforward Neural Network (FNN)

| Actual \ Predicted | Budget | Mid-Range | Premium |
|--------------------|--------|-----------|---------|
| **Budget** | 2,648 | 1,837 | 2,335 |
| **Mid-Range** | 2,652 | 1,873 | 2,299 |
| **Premium** | 2,658 | 1,799 | 2,370 |

### XGBoost Classifier

| Actual \ Predicted | Budget | Mid-Range | Premium |
|--------------------|--------|-----------|---------|
| **Budget** | 3,025 | 1,935 | 1,860 |
| **Mid-Range** | 2,018 | 2,969 | 1,837 |
| **Premium** | 1,952 | 1,887 | 2,988 |

---

## 🔍 Results & Analysis

- **Why Accuracy Dropped from 99%+ to ~44%**: Removing `service fee` eliminated direct target leakage. Because nightly Airbnb prices depend heavily on unlisted factors (photos, interior quality, amenities, seasonality, exact neighborhood prestige), the remaining 14 tabular attributes carry substantial overlap across **Budget**, **Mid-Range**, and **Premium**.
- **XGBoost Clearly Outperforms FNN**: On the clean 14-feature tabular dataset, **XGBoost** achieved **43.88%** accuracy (+10.22 percentage points over FNN's **33.66%**, which sits close to the 3-class random baseline of ~33.3%).
- **Training Curve (FNN)**: Both training and validation accuracy plateaued flat near `~0.33–0.35`, showing that the MLP struggled to separate non-linear class boundaries from the 14 available features alone.
- **Global SHAP Feature Importance (Top Features)**: After removing `service fee`, geographic coordinates and activity metrics took the lead:
  1. `long` (Longitude)
  2. `lat` (Latitude)
  3. `reviews per month`
  4. `availability 365`
  5. `number of reviews`
  6. `Construction year`
  7. `minimum nights`
  8. `review rate number`
  9. `calculated host listings count`
  10. `room type Private room`

### Strengths & Weaknesses

| Model | Strengths | Weaknesses | Best Use Case |
|-------|-----------|------------|---------------|
| **XGBoost Classifier** | Highest clean accuracy (43.88%), clear class separation over baseline, fast tree SHAP explanations | Tree-based decision boundaries only | Primary tabular classifier & XAI baseline |
| **Feedforward Neural Network (FNN)** | Smooth probability output, modular deep learning architecture | Accuracy plateaus near random baseline (~33.66%) on 14 overlapping tabular features | Deep learning comparison & future multimodal fusion |

---

## 🎨 Key Features

- **Interactive Dark-Slate Workspace**: Split layout with parameter controls on the left and NYC map, prediction badges, probability bars, and local SHAP chart on the right.
- **Presets & Random Sampling**: Instant presets for **Manhattan**, **Brooklyn**, and random CSV rows (**Acak CSV**).
- **Benchmark & Matrices**: Side-by-side confusion matrices, FNN training curve, and global SHAP importance chart.
- **Map & Data Exploration**: Interactive NYC map (`st.map`) with multi-filter support (borough, room type, price range).

---

## 🚀 Installation & Usage

```bash
git clone https://github.com/poppyy05/UAP_ML.git
cd UAP_ML
pdm install
pdm run streamlit run src/app.py
```

The application opens in your browser at `http://localhost:8501`.

---

## 🌐 Live Demo

- **GitHub Repository**: https://github.com/poppyy05/UAP_ML.git
- **Streamlit Community Cloud**: `<TEMPEL_LINK_LIVE_DEMO_KAMU>`

---

## 📁 Project Structure
```text
UAP_ML/
├── artifacts/                  # Saved 14-feature models, preprocessor, SHAP sample & metrics
├── data/                       # Airbnb_Open_Data.csv.zip / CSV
├── src/
│   └── app.py                  # Unified training, inference, SHAP & Streamlit UI
├── pyproject.toml              # PDM project configuration
├── requirements.txt            # Streamlit Cloud deployment dependencies
├── README.md                   # Project documentation
└── .gitignore
```

---

## 🛠️ Technologies Used

Python 3.10+ · Streamlit · TensorFlow/Keras · XGBoost · scikit-learn · SHAP · Matplotlib · Seaborn · PDM

---

## 📈 Future Improvements

1. Enrich features with listing descriptions (NLP/TF-IDF or embeddings) and amenities count to improve separation beyond the 14 tabular attributes.
2. Add FNN local explanation (e.g., `KernelExplainer` on a small background set) for direct XAI parity.
3. Experiment with hyperparameter tuning (`Optuna`) and target encoding for neighborhood granularity.

---

## 📚 References

- Kaggle — *New York City Airbnb Open Data*.
- Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD.
- Lundberg, S. M., & Lee, S. I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.
- Streamlit Documentation — https://docs.streamlit.io/

---

## 👥 Contributors

- **Damar Galih Pristianto** — ML Pipeline, Streamlit App & Documentation

---

## 📞 Contact

- **GitHub**: [@poppyy05](https://github.com/poppyy05)
- **Repository**: https://github.com/poppyy05/UAP_ML.git
