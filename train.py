import os
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import boto3
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# 1. Настройки

S3_ENDPOINT = "https://storage.yandexcloud.net"
S3_REGION = "ru-central1"
S3_BUCKET = "mlops26-course-bucket"
S3_KEY = "prepared/listings.csv"

TRAIN_DATE = pd.Timestamp("2026-03-21")
VAL_DATE = pd.Timestamp("2026-06-19")
TEST_DATE = pd.Timestamp("2026-09-17")

TARGET = "price"
NUMERIC_FEATURES: List[str] = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
]
CATEGORICAL_FEATURES: List[str] = [
    "neighbourhood_cleansed", "property_type", "room_type",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RANDOM_STATE = 42
RF_PARAMS = {"n_estimators": 100, "random_state": RANDOM_STATE, "n_jobs": -1}
MODEL_PATH = Path("/artifacts/model.pkl")


# 6. Сохранение модели

def save_pipeline(pipeline: Pipeline, path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(pipeline, f)
    print(f"Pipeline saved to {path}")


# 7. Обучение и оценка модели

def main(model_path: Path = MODEL_PATH) -> None:
    s3 = create_s3_client()
    df = read_s3_csv(s3, S3_BUCKET, S3_KEY)
    print("Dataset shape:", df.shape)
    df = clean_listings(df)

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_by_snapshot(df)
    for name, X_part in [
        ("Train", X_train),
        ("Validation", X_val),
        ("Test", X_test),
    ]:
        print(f"{name}: {X_part.shape}")

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)

    for split_name, X_part, y_part in [
        ("Validation", X_val, y_val),
        ("Test", X_test, y_test),
    ]:
        for model_name, y_pred in [
            ("Random Forest + log", pipeline.predict(X_part)),
            ("DummyRegressor (mean)", baseline.predict(X_part)),
        ]:
            metrics = evaluate(y_part, y_pred)
            print(f"{split_name} | {model_name}:")
            for name, value in metrics.items():
                print(f"  {name}: {value:.4f}")

    save_pipeline(pipeline, model_path)


if __name__ == "__main__":
    main()
