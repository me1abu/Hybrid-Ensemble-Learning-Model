# Hybrid Ensemble Learning Model for High-Accuracy Prediction Systems

> AI/ML Course Project | Domain: Medical | Dataset: Breast Cancer Wisconsin

---

## Overview

This project implements a **Hybrid Ensemble Learning** system that combines multiple machine learning models using **Soft Voting** and **Stacking** strategies to achieve high-accuracy prediction on a medical dataset.

The Breast Cancer Wisconsin (Diagnostic) dataset is used — a binary classification task to distinguish **malignant** from **benign** tumors based on 30 numeric features derived from digitized FNA images.

---

## Results

| Model | Accuracy | AUC-ROC | F1-Score | Recall |
|---|---|---|---|---|
| Logistic Regression | 97.37% | 99.71% | 97.95% | 98.96% |
| SVM | 96.49% | 99.66% | 97.26% | 98.73% |
| Random Forest | 96.49% | 99.66% | 97.26% | 100% |
| Gradient Boosting | 95.61% | 99.44% | 96.55% | 100% |
| AdaBoost | 95.61% | 99.00% | 96.55% | 98.31% |
| Decision Tree | 93.86% | 96.19% | 95.20% | 99.37% |
| Naive Bayes | 92.98% | 98.84% | 94.37% | 98.73% |
| **Voting Ensemble** | **95.61%** | **99.50%** | **96.55%** | **98.31%** |
| **Stacking Ensemble** | **94.74%** | **99.44%** | **95.89%** | **98.31%** |

Both ensemble models achieve **AUC-ROC > 0.994** — near-perfect class discrimination.

---

## Project Structure

```
├── Hybrid_Ensemble_Learning.ipynb   # Main notebook (fully executable)
├── Project_Report.docx              # Detailed project report
├── Hybrid_Ensemble_Slides.pptx      # Presentation slides (9 slides)
├── requirements.txt                 # Python dependencies
└── README.md
```

---

## Methodology

### Dataset
- **Source**: Breast Cancer Wisconsin (Diagnostic) — UCI / sklearn built-in
- **Samples**: 569 | **Features**: 30 | **Classes**: 2 (Malignant, Benign)
- **Split**: 80% train / 20% test (stratified)

### Preprocessing
- `StandardScaler` normalization
- Stratified train-test split
- 5-Fold Stratified Cross-Validation

### Base Models
1. Logistic Regression
2. Decision Tree
3. Gaussian Naive Bayes
4. Support Vector Machine (RBF kernel)
5. Random Forest
6. Gradient Boosting
7. AdaBoost

### Ensemble Strategies

**Soft Voting** — Averages class probabilities from RF, GB, SVM, and LR. Final class = highest average probability.

**Stacking** — Two-level architecture:
- Level 0: RF, GB, SVM, AdaBoost generate out-of-fold meta-features (5-fold CV)
- Level 1: Logistic Regression meta-learner combines them

---

## Setup & Usage

### 1. Clone the repo
```bash
git clone https://github.com/your-username/hybrid-ensemble-learning.git
cd hybrid-ensemble-learning
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebook
```bash
jupyter notebook Hybrid_Ensemble_Learning.ipynb
```

Run all cells top to bottom. No external dataset download needed — the Breast Cancer dataset loads directly from `sklearn.datasets`.

---

## Dependencies

| Package | Purpose |
|---|---|
| `scikit-learn` | ML models, ensemble methods, metrics |
| `pandas` | Data manipulation |
| `numpy` | Numerical computation |
| `matplotlib` | Plotting |
| `seaborn` | Statistical visualization |
| `jupyter` | Notebook environment |

---

## Key Concepts

- **Ensemble Learning** — combining multiple models to reduce variance and improve generalization
- **Soft Voting** — probability-weighted combination of classifiers
- **Stacking** — learning an optimal combination via a meta-learner
- **AUC-ROC** — primary metric for medical classification (threshold-independent)
- **Recall** — prioritized in medical settings to minimize false negatives (missed cancers)

---

## License

This project is for academic/educational purposes.
