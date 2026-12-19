import os
import pickle
from pathlib import Path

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


# 1. Settings

S3_ENDPOINT = "https://storage.yandexcloud.net"
S3_REGION = "ru-central1"
S3_BUCKET = "mlops26-course-bucket"
S3_KEY = "prepared/listings.csv"

TRAIN_DATE = pd.Timestamp("2026-03-21")
VAL_DATE = pd.Timestamp("2026-06-19")
TEST_DATE = pd.Timestamp("2026-09-17")

TARGET = "price"

NUMERIC_FEATURES = [
    "latitude", "longitude", "accommodates",
    "bathrooms", "bedrooms", "beds", "minimum_nights",
]

CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed", "property_type", "room_type",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RANDOM_STATE = 42

RF_PARAMS = {
    "n_estimators": 100,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

MODEL_PATH = Path("/artifacts/model.pkl")


# 2. Loading data from S3

def create_s3_client():
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=os.environ["KEY_ID"],
        aws_secret_access_key=os.environ["ACCESS_KEY"],
        region_name=S3_REGION,
    )


def read_s3_csv(client, bucket, key):
    response = client.get_object(Bucket=bucket, Key=key)
    try:
        return pd.read_csv(response["Body"], dtype={"listing_id": str})
    finally:
        response["Body"].close()


# 3. Data preparation

def clean_listings(data):
    data = data.copy()

    data["snapshot_date"] = pd.to_datetime(
        data["snapshot_date"], errors="raise"
    )

    data[TARGET] = pd.to_numeric(data[TARGET], errors="raise")

    print("Full duplicates:", data.duplicated().sum())
    print(
        "Repeated listing_id within a snapshot:",
        data.duplicated(subset=["listing_id", "snapshot_date"]).sum()
    )

    valid_price = np.isfinite(data[TARGET]) & (data[TARGET] > 0)

    print(
        "Excluded rows with invalid price:",
        int((~valid_price).sum())
    )

    return data.loc[valid_price].copy()


def split_by_snapshot(data):
    expected = {TRAIN_DATE, VAL_DATE, TEST_DATE}
    actual = set(pd.DatetimeIndex(data["snapshot_date"].unique()))

    if actual != expected:
        raise ValueError(f"Unexpected snapshot dates: {sorted(actual)}")

    parts = []

    for date in (TRAIN_DATE, VAL_DATE, TEST_DATE):
        subset = data.loc[data["snapshot_date"] == date]

        if subset.empty:
            raise ValueError(f"Empty snapshot: {date}")

        parts.append((
            subset[FEATURES].copy(),
            subset[TARGET].copy()
        ))

    return tuple(parts)


# 4. Pipeline

def build_pipeline():
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median"),
                NUMERIC_FEATURES
            ),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                CATEGORICAL_FEATURES
            ),
        ],
        sparse_threshold=0,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", TransformedTargetRegressor(
            regressor=RandomForestRegressor(**RF_PARAMS),
            func=np.log1p,
            inverse_func=np.expm1
        ))
    ])


# 5. Model evaluation

def evaluate(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


# 6. Save pipeline

def save_pipeline(pipeline, path=MODEL_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("wb") as f:
        pickle.dump(pipeline, f)

    print(f"Pipeline saved to {path}")


# 7. Training

def main(model_path=MODEL_PATH):
    s3 = create_s3_client()

    df = read_s3_csv(s3, S3_BUCKET, S3_KEY)
    print("Dataset shape:", df.shape)

    df = clean_listings(df)

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_by_snapshot(df)

    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Test:", X_test.shape)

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
            print(f"{split_name} | {model_name}:")

            for name, value in evaluate(y_part, y_pred).items():
                print(f"  {name}: {value:.4f}")

    save_pipeline(pipeline, model_path)


if __name__ == "__main__":
    main()
