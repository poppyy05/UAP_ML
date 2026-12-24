# 🗽 NYC Airbnb Price Classifier
### Multi-Class Price Category Classification Using Feedforward Neural Network, XGBoost & Explainable AI (SHAP)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-green.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/XAI-SHAP-red.svg)](https://shap.readthedocs.io/)

<div align="center">
  <img src="https://img.shields.io/badge/Best%20Accuracy-99.6%25-brightgreen" alt="Best Accuracy">
  <img src="https://img.shields.io/badge/Models-2-blue" alt="Models">
  <img src="https://img.shields.io/badge/Classes-3-purple" alt="Classes">
</div>

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Models Architecture](#-models-architecture)
- [Performance Comparison](#-performance-comparison)
- [Detailed Per-Class Confusion Matrix](#-detailed-per-class-confusion-matrix)
- [Error Analysis](#-error-analysis)
- [Key Features](#-key-features)
- [Installation](#-installation)
- [Usage](#-usage)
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

### 🎓 Academic Context
- **Course**: Machine Learning — Final Exam (UAP)
- **Institution**: University of Muhammadiyah Malang
- **Project Type**: Final Assignment (UAP)

### 🌟 Project Highlights
- Two complementary tabular models (**FNN** and **XGBoost**) with unified preprocessing
- Explainable AI (**SHAP**) for both local per-listing reasoning and global feature importance
- Interactive dark-slate workspace with NYC coordinate map and borough/room filters
- Preset scenarios and random dataset sampling for instant model testing
- Artifact caching (`artifacts/`) for fast startup and reproducible evaluation

---

## 📊 Dataset

### Dataset Information
- **Source**: Kaggle — New York City Airbnb Open Data (`Airbnb_Open_Data.csv` inside `Airbnb_Open_Data.csv.zip`)
- **Total Records**: >100,000 raw tabular rows (filtered to valid positive prices up to $2,000/night)
- **Classes**: 3 price tiers (**Budget**, **Mid-Range**, **Premium**)
- **Active Features**: 15 features (5 categorical + 10 numerical)
- **Preprocessing**: Currency cleaning (`$` and `,`), borough typo normalization (`brookln` → `Brooklyn`, `manhatan` → `Manhattan`), median/mode imputation, `StandardScaler`, and `OneHotEncoder`

### Class Distribution (Test Set Evaluation Sample)

| Price Category | Test Samples | Role |
|----------------|--------------|------|
| **Budget** | 6,820 | Lower price tier |
| **Mid-Range** | 6,824 | Middle price tier |
| **Premium** | 6,827 | Upper price tier |
| **Total** | **20,471** | Stratified evaluation split |

### 📈 Preprocessing & Leakage Note
- `service fee` is strongly correlated with listing `price` in `Airbnb_Open_Data.csv`, which contributes to the near-ceiling accuracy (~0.992–0.996) observed on the test split.
- For production and evaluation defense, both the observed metrics and the strong influence of `service fee` and geographic coordinates (`lat`, `long`) are highlighted transparently.

---

## 🏗️ Models Architecture

### 1️⃣ Feedforward Neural Network (FNN)

**Architecture Overview:**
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

**Key Features:**
- Multi-layer perceptron trained on preprocessed numerical and one-hot encoded categorical features
- `BatchNormalization` and `Dropout` to stabilize gradients and mitigate overfitting
- `EarlyStopping` on validation loss

**Training Configuration:**
- Optimizer: Adam (`lr=1e-3`)
- Loss: Sparse Categorical Crossentropy
- Batch Size: 256 (up to 25 epochs with early stopping)

---

### 2️⃣ XGBoost Classifier

**Architecture Overview:**
```text
Input (Encoded Tabular Features)
    ↓
Gradient Boosted Decision Trees (multi:softprob)
    ↓
Class Probabilities (Budget, Mid-Range, Premium)
```

**Key Features:**
- Multi-class gradient boosting (`n_estimators=250`, `max_depth=6`, `learning_rate=0.08`)
- Subsampling (`subsample=0.85`, `colsample_bytree=0.85`)
- Native compatibility with `shap.TreeExplainer`

---

## 📊 Performance Comparison

### 🏆 Overall Accuracy Comparison

| Model | Accuracy | Macro F1 | Precision | Recall | Artifacts |
|-------|----------|----------|-----------|--------|-----------|
| **XGBoost Classifier** | **0.996** | **0.996** | **0.996** | **0.996** | `xgb_model.joblib` |
| **Feedforward Neural Network (FNN)** | 0.992 | 0.992 | 0.992 | 0.992 | `fnn_model.keras` |

### 📈 Performance Visualization
```text
Overall Accuracy
XGBoost Classifier   ████████████████████████████████████████████████  99.6%
FNN                  ███████████████████████████████████████████████   99.2%
```

### 💻 Training & Global SHAP Insights
- **FNN Accuracy Curve**: Train and validation accuracy converge rapidly near `1.0` across epochs (`0`–`24`).
- **Global SHAP Importance**: `service fee` dominates global impact, followed by `lat`, `long`, `reviews per month`, and `number of reviews`.

---

## 🎯 Detailed Per-Class Confusion Matrix

### Feedforward Neural Network (FNN)

| Actual \ Predicted | Budget | Mid-Range | Premium |
|--------------------|--------|-----------|---------|
| **Budget** | 6,788 | 32 | 0 |
| **Mid-Range** | 38 | 6,733 | 53 |
| **Premium** | 0 | 41 | 6,786 |

### XGBoost Classifier

| Actual \ Predicted | Budget | Mid-Range | Premium |
|--------------------|--------|-----------|---------|
| **Budget** | 6,802 | 17 | 1 |
| **Mid-Range** | 16 | 6,794 | 14 |
| **Premium** | 1 | 33 | 6,793 |

---

## 🔍 Error Analysis

### Confusion Patterns & Observations
- **FNN total misclassifications**: 164 samples (highest cross-error between `Mid-Range` and `Premium` with 94 combined errors).
- **XGBoost total misclassifications**: 82 samples (roughly half the error count of FNN, with balanced low off-diagonal counts).
- **Sample Disagreement Case (`Budget` — `$302/malam`)**: On the inspected random sample, **XGBoost** correctly predicted **Budget** (`85.5%`), whereas **FNN** predicted **Mid-Range** (`98.9%`). Local SHAP for **Budget** showed positive push from `long` and `minimum nights` and negative pull from `service fee`.

### Strengths & Weaknesses

| Model | Strengths | Weaknesses | Best Use Case |
|-------|-----------|------------|---------------|
| **XGBoost Classifier** | Highest accuracy (99.6%), lowest error count, fast exact/tree SHAP explanations | Tree-based decision boundaries only | Primary tabular classifier & XAI baseline |
| **Feedforward Neural Network (FNN)** | Strong non-linear representation (99.2%), smooth probability calibration | Slower training & less direct SHAP than trees | Deep learning comparison & future multimodal fusion |

---

## 🎨 Key Features

### 🔮 Interactive Prediction & SHAP
- Quick presets (**Manhattan**, **Brooklyn**) and random dataset sampling (**Acak CSV**)
- Side-by-side probability bars for **FNN** and **XGBoost**
- Local SHAP horizontal bar chart explaining each prediction

### 📊 Benchmark & Metrics
- Summary table for Accuracy, Macro F1, Precision, and Recall
- Side-by-side confusion matrices, FNN accuracy curve, and global SHAP ranking

### 🗺️ Map & Data Exploration
- Interactive NYC map (`st.map`) and multi-filter exploration by borough, room type, and price range

---

## 🚀 Installation

### Prerequisites
- Python 3.10 or higher
- PDM package manager
- Git

### Step 1: Clone Repository
```bash
git clone https://github.com/poppyy05/UAP_ML.git
cd UAP_ML
```

### Step 2: Install Dependencies
```bash
pdm install
```

### Step 3: Dataset & Artifacts
Place `Airbnb_Open_Data.csv.zip` (or `Airbnb_Open_Data.csv`) inside `data/`. Trained artifacts are stored in `artifacts/` (`fnn_model.keras`, `xgb_model.joblib`, `preprocessor.joblib`, `label_encoder.joblib`, `shap_sample.joblib`, `eda_sample.csv`, `metrics_summary.json`).

---

## 💻 Usage

### Running Locally
```bash
pdm run streamlit run src/app.py
```

The application opens in your browser at `http://localhost:8501`.

---

## 🌐 Live Demo

- **GitHub Repository**: https://github.com/poppyy05/UAP_ML.git
- **Streamlit Community Cloud**: `(https://uap-ml-airbnb-nyc.streamlit.app/)`

---

## 📁 Project Structure
```text
UAP_ML/
├── artifacts/                  # Saved models, preprocessor, SHAP sample & metrics
├── data/                       # Airbnb_Open_Data.csv.zip / CSV
├── src/
│   └── app.py                  # Unified training, inference, SHAP & Streamlit UI
├── pyproject.toml              # PDM project configuration
├── pdm.lock                    # Locked dependencies
├── requirements.txt            # Deployment requirements (if used)
├── README.md                   # Project documentation
└── .gitignore
```

---

## 🛠️ Technologies Used

- ![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
- ![Streamlit](https://img.shields.io/badge/Streamlit-1.37-red?logo=streamlit)
- ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow)
- ![XGBoost](https://img.shields.io/badge/XGBoost-ML-green)
- ![scikit-learn](https://img.shields.io/badge/scikit--learn-Preprocessing-blue)
- ![SHAP](https://img.shields.io/badge/SHAP-XAI-red)
- ![PDM](https://img.shields.io/badge/PDM-Package_Manager-purple)

---

## 📈 Future Improvements

1. Run sensitivity ablation excluding `service fee` to verify generalization without pricing metadata.
2. Add FNN local explanation (e.g., `KernelExplainer` on a small background set) for direct XAI parity.
3. Embed exported PNG figures from `assets/` if additional static visual proof is desired.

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
