import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# 1. Подключение к S3

S3_BUCKET = "mlops26-course-bucket"
S3_KEY = "prepared/train.csv"

s3 = boto3.client(
    "s3",
    endpoint_url="https://storage.yandexcloud.net",
    aws_access_key_id=os.environ["KEY_ID"],
    aws_secret_access_key=os.environ["ACCESS_KEY"],
    region_name="ru-central1"
)


# 2. Загрузка данных

response = s3.get_object(
    Bucket=S3_BUCKET,
    Key=S3_KEY
)

df = pd.read_csv(response["Body"])

print("Dataset shape:", df.shape)


# 3. Подготовка данных

X = df.drop(columns=[
    "price",
    "listing_id",
    "snapshot_date"
])

y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

numeric_features = (
    X_train.select_dtypes(include="number")
    .columns.tolist()
)

categorical_features = (
    X_train.select_dtypes(include=["object", "string"])
    .columns.tolist()
)


# 4. Предобработка

preprocessor = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"),
         numeric_features),

        ("cat", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), categorical_features)
    ]
)


# 5. Создание Pipeline

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", TransformedTargetRegressor(
        regressor=RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),
        func=np.log1p,
        inverse_func=np.expm1
    ))
])


# 6. Обучение

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)



mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R²: {r2:.4f}")


# 7. Сохранение модели

model_dir = Path("/artifacts")
model_dir.mkdir(parents=True, exist_ok=True)

model_path = model_dir / "model.pkl"

with open(model_path, "wb") as f:
    pickle.dump(pipeline, f)

print(f"Pipeline saved to {model_path}")
