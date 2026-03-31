#!/usr/bin/env python
# kaggle_submission.py
# Generates submission.csv for Health Insurance Cross-Sell Prediction
# Uses LightGBM trained on full training data

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
except ImportError:
    raise ImportError("Run: pip install lightgbm")

# ======================
# Paths
# ======================
BASE = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(BASE, "kaggle", "train.csv")
TEST_PATH  = os.path.join(BASE, "kaggle", "test.csv")
OUT_PATH   = os.path.join(BASE, "submission.csv")


# ======================
# Feature Engineering
# ======================
def engineer_features(df, top_channels=None):
    df = df.copy()
    df["Gender"]         = df["Gender"].map({"Male": 1, "Female": 0})
    df["Vehicle_Damage"] = df["Vehicle_Damage"].map({"Yes": 1, "No": 0})
    df["Vehicle_Age"]    = df["Vehicle_Age"].map({"< 1 Year": 0, "1-2 Year": 1, "> 2 Years": 2})

    df["Annual_Premium_log"] = np.log1p(df["Annual_Premium"])
    df["Age_bin"] = pd.cut(df["Age"], bins=[0, 30, 45, 60, 100], labels=[0, 1, 2, 3]).astype(int)
    df["Damage_No_Insurance"]  = df["Vehicle_Damage"] * (1 - df["Previously_Insured"])
    df["Age_x_VehicleAge"]     = df["Age"] * df["Vehicle_Age"]
    df["Premium_per_Vintage"]  = df["Annual_Premium_log"] / (df["Vintage"] + 1)

    if top_channels is None:
        top_channels = df["Policy_Sales_Channel"].value_counts().nlargest(10).index
    df["Channel_grouped"] = df["Policy_Sales_Channel"].apply(
        lambda x: x if x in top_channels else -1
    )
    return df, top_channels


# ======================
# Load & Prepare Training Data
# ======================
print("Loading training data...")
df_train = pd.read_csv(TRAIN_PATH).drop("id", axis=1)
df_train, top_channels = engineer_features(df_train)

X = df_train.drop("Response", axis=1)
y = df_train["Response"].values

neg, pos = np.bincount(y)
scale_pos_weight = neg / pos
print(f"Train samples: {len(X)}, scale_pos_weight: {scale_pos_weight:.2f}")


# ======================
# Train LightGBM on Full Data
# ======================
print("Training LightGBM...")
model = lgb.LGBMClassifier(
    n_estimators=1000,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    min_child_samples=20,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)
model.fit(X, y)
print("Training complete.")


# ======================
# Load & Prepare Test Data
# ======================
print("Loading test data...")
df_test = pd.read_csv(TEST_PATH)
ids = df_test["id"]
df_test = df_test.drop("id", axis=1)
df_test, _ = engineer_features(df_test, top_channels=top_channels)

# Align columns with training
df_test = df_test[X.columns]


# ======================
# Predict & Save
# ======================
print("Generating predictions...")
probs = model.predict_proba(df_test)[:, 1]

submission = pd.DataFrame({"id": ids, "Response": probs})
submission.to_csv(OUT_PATH, index=False)
print(f"Saved: {OUT_PATH}")
print(submission.head())
print(f"\nTotal predictions: {len(submission)}")
print(f"Mean predicted probability: {probs.mean():.4f}")
