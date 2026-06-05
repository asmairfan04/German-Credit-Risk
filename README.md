# German Credit Risk Classification — Perceptron & SMOTENC

Binary credit risk classification (good / bad) on the **German Credit Dataset** using a Linear Perceptron, with mixed-type preprocessing, SMOTENC oversampling for imbalanced classes, feature selection, and hyperparameter tuning.

## Dataset

[German Credit Data](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) — 1,000 loan applicants, 20 features (mix of numerical and categorical), binary target (good credit / bad credit risk).

Dataset file: [`german_credit_data.csv`](german_credit_data.csv)

**Key features:** Checking account status, Credit duration, Credit history, Credit amount, Savings account, Employment duration, Age, Housing, Job type, and more.

## Tasks (R1 – R7)

### R1 — Preprocessing Mixed-Type Data
- **Numerical features** (7): `Duration`, `Credit amount`, `Age`, etc. → `MinMaxScaler`
- **Categorical features** (13): `Checking account`, `Purpose`, `Job`, etc. → `OrdinalEncoder`
- **Target**: `LabelEncoder` on class column
- 60/20/20 train/test/val split

### R2 — Linear Perceptron Baseline
- Trained `Perceptron` on preprocessed training data
- Evaluated with **F1 score per class** — minority class (bad credit) significantly underperforming due to class imbalance (700 good vs 300 bad)

### R3 — SMOTENC Oversampling
- Applied **SMOTENC** (SMOTE for mixed Numerical + Categorical data) to handle class imbalance
- `categorical_features` indices explicitly passed to preserve encoding integrity
- Re-trained Perceptron — minority class F1 improved substantially

### R4 — Effect of SMOTENC Analysis
> Before SMOTENC: strong bias toward the majority (good credit) class. After SMOTENC: F1 scores balanced across both classes — model now identifies bad credit risk more reliably.

### R5 — Feature Importance (Least Significant)
- Ranked by absolute Perceptron coefficients post-SMOTENC
- **Least significant**: `Employment since` and `Purpose` — weak correlation with credit outcome
- Dropped both and retrained; visualised results with confusion matrix

### R6 — Feature Importance (Most Significant)
- **Most significant predictors**: `Checking account` and `Saving accounts` — largest absolute coefficients, strongest signal for credit risk classification

### R7 — SMOTENC Hyperparameter Grid Search
- Grid search over `sampling_strategy` ∈ [0.1–1.0] × `k_neighbors` ∈ [1–20] (200 combinations)
- Optimised on validation F1 (macro)
- **Best params**: `sampling_strategy=1.0`, `k_neighbors=6`
- Retrained with optimal params → evaluated on validation and test sets

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)

**Key libraries:** `scikit-learn`, `imbalanced-learn` (SMOTENC), `pandas`, `numpy`, `seaborn`, `matplotlib`

## Setup

```bash
pip install scikit-learn imbalanced-learn pandas numpy matplotlib seaborn jupyter
jupyter notebook German_Credit_Risk.ipynb
```

## Key Findings

| Finding | Detail |
|---------|--------|
| Most significant features | Checking account status and Savings account balance |
| Least significant features | Employment since and Purpose of loan |
| Class imbalance fix | SMOTENC balanced minority class (bad credit) from ~30% → 50% |
| Optimal SMOTENC params | `sampling_strategy=1.0`, `k_neighbors=6` |
