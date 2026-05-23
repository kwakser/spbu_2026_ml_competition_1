import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_percentage_error

df = pd.read_csv("test_x.csv")
df = df.replace(-999, np.nan)

df["rooms_4"] = df["rooms_4"].replace({
    "студия": 0,
    ">=4": 4
})
df["rooms_4"] = pd.to_numeric(df["rooms_4"], errors="coerce")

df["agreement_date"] = pd.to_datetime(df["agreement_date"])

df["year"] = df["agreement_date"].dt.year
df["month"] = df["agreement_date"].dt.month

df = df.drop(columns=["agreement_date"])

cat_features = [
    "region_name_cat",
    "district_cat",
    "corpus_cat",
    "developer_cat",
    "hc_name_cat",
    "interior_cat",
    "class_cat",
    "stage_cat"
]

num_cols = df.select_dtypes(include=[np.number]).columns

nan_features = pd.DataFrame({
    col + "_nan": df[col].isna().astype(int)
    for col in num_cols
})

df = pd.concat([df, nan_features], axis=1)

df = df.copy()
distance_cols = [col for col in num_cols if "distance" in col]

for col in num_cols:
    df[col + "_nan"] = df[col].isna().astype(int)

    if col in distance_cols:
        df[col] = df[col].fillna(df[col].max())
    else:
        df[col] = df[col].fillna(df[col].median())

new_features = pd.DataFrame({
    "price_per_room": df["square"] / (df["rooms_4"] + 1),
    "floor_ratio": df["floor"] / (df["location_mean_levels_mean"] + 1)
})

df = pd.concat([df, new_features], axis=1)

df.to_csv('preprocessed_test.csv', index=False)