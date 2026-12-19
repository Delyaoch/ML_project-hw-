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


# 2. Загрузка данных из S3

def create_s3_client():
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=os.environ["KEY_ID"],
        aws_secret_access_key=os.environ["ACCESS_KEY"],
        region_name=S3_REGION,
