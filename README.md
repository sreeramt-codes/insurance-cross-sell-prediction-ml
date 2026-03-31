# Insurance Cross-Sell Prediction — Linear Models vs MLP

Binary classification project predicting whether a health insurance customer will be interested in vehicle insurance. Built from scratch using only NumPy — no ML frameworks.

**Dataset:** [Health Insurance Cross-Sell Prediction](https://www.kaggle.com/datasets/anmolkumar/health-insurance-cross-sell-prediction) — 381k samples, 10 features, 87.7% class imbalance.

## Results

| Model | F1 | ROC-AUC | Notes |
|---|---|---|---|
| Logistic Regression (scratch) | 0.437 | — | Balanced training, auto-tuned threshold |
| MLP (scratch) | 0.443 | — | 2 hidden layers, mini-batch SGD |
| XGBoost | 0.459 | 0.857 | scale_pos_weight, 500 trees |
| LightGBM | 0.458 | 0.856 | scale_pos_weight, 1000 trees |

## Approach

- Implemented Logistic Regression and MLP from scratch using NumPy
- Handled class imbalance via random undersampling (balanced 1:1 training set)
- Auto-tuned classification thresholds by sweeping 0.10–0.90 and maximising F1
- Compared against production-grade XGBoost/LightGBM with SHAP explainability

## Setup

```bash
pip install numpy pandas matplotlib scikit-learn xgboost lightgbm shap
```

Download `train.csv` from Kaggle and place in a `kaggle/` folder.

## Files

| File | Description |
|---|---|
| `insurance_crosssell_classification.ipynb` | From-scratch LR + MLP implementation |
| `production_approach.ipynb` | XGBoost, LightGBM, SHAP explainability |
| `kaggle_dataset_download.py` | Downloads dataset via kagglehub |
| `kaggle_submission.py` | Generates Kaggle submission CSV |
| `experiments/` | Experiment variants (full batch, undersample, optimized) |
