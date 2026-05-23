import pandas as pd
import numpy as np

from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import lightgbm

from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_percentage_error

import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("data.csv")
test = pd.read_csv("test_x.csv")


def basic_preprocess(data):
    data = data.copy()
    data.replace(-999, np.nan, inplace=True)

    # rooms
    if "rooms_4" in data.columns:
        data["rooms_4"] = data["rooms_4"].replace({
            "студия": 0,
            ">=4": 4
        })
        data["rooms_4"] = pd.to_numeric(data["rooms_4"], errors="coerce")

    if "agreement_date" in data.columns:
        data["agreement_date"] = pd.to_datetime(data["agreement_date"], errors="coerce")
        data["year"] = data["agreement_date"].dt.year
        data["month"] = data["agreement_date"].dt.month
        data.drop(columns=["agreement_date"], inplace=True)

    return data


def fill_na_and_flags(X):
    X = X.copy()

    num_cols = X.select_dtypes(include=[np.number]).columns

    for col in num_cols:
        X[col + "_nan"] = X[col].isna().astype(int)

        if "distance" in col:
            X[col] = X[col].fillna(X[col].max())
        else:
            X[col] = X[col].fillna(X[col].median())

    return X


def engineer_features(X):
    X = X.copy()
    for col in ["square", "rooms_4"]:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce")

    if {"square", "rooms_4"}.issubset(X.columns):
        X["square_per_room"] = X["square"] / (X["rooms_4"] + 1)
        X["log_square"] = np.log1p(X["square"])

    if "month" in X.columns:
        X["month_sin"] = np.sin(2 * np.pi * X["month"] / 12)
        X["month_cos"] = np.cos(2 * np.pi * X["month"] / 12)

    # distances
    distance_cols = [c for c in X.columns if "distance" in c]
    if distance_cols:
        X["total_distance"] = X[distance_cols].sum(axis=1)

    return X


def handle_outliers(X):
    X = X.copy()
    num_cols = X.select_dtypes(include=[np.number]).columns

    for col in num_cols:
        if "distance" in col:
            continue

        mean = X[col].mean()
        std = X[col].std()

        X[col] = X[col].clip(mean - 3*std, mean + 3*std)

    return X

df = basic_preprocess(df)
test = basic_preprocess(test)

df["price_target"] = np.log1p(df["price_target"])

X = df.drop(columns=["price_target"])
y = df["price_target"]

cat_features = [
    "region_name_cat",
    "district_cat",
    "developer_cat",
    "class_cat"
]

cat_features = [c for c in cat_features if c in X.columns]

X = fill_na_and_flags(X)
X = engineer_features(X)
X = handle_outliers(X)

for col in cat_features:
    X[col] = X[col].astype(str)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

models = []
scores = []

for i, (train_idx, val_idx) in enumerate(kf.split(X)):
    print(f"Fold {i+1}")

    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    model = CatBoostRegressor(
        iterations=5000,
        learning_rate=0.02,
        depth=8,
        l2_leaf_reg=7,
        random_strength=1,
        loss_function="MAPE",
        eval_metric="MAPE",
        verbose=300,
        early_stopping_rounds=200,
        task_type="CPU"
    )

    model.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        cat_features=cat_features
    )

    preds = np.expm1(model.predict(X_val))
    real = np.expm1(y_val)

    score = mean_absolute_percentage_error(real, preds)
    print("MAPE:", score)

    scores.append(score)
    models.append(model)

print("\nCV:", np.mean(scores))

def preprocess_test(test, train_cols):
    test = fill_na_and_flags(test)
    test = engineer_features(test)
    for col in train_cols:
        if col not in test.columns:
            test[col] = 0

    return test[train_cols]


test_processed = preprocess_test(test, X.columns)

for col in cat_features:
    if col in test_processed.columns:
        test_processed[col] = test_processed[col].astype(str)

preds = []

for model in models:
    p = np.expm1(model.predict(test_processed))
    preds.append(p)

final_preds = np.mean(preds, axis=0)

submission = pd.DataFrame({
    "id": test.get("id", range(len(final_preds))),
    "price_target": final_preds
})

submission.to_csv("submission.csv", index=False)