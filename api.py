import logging
import os
import pickle
from contextlib import asynccontextmanager
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger("airbnb-api")
logging.basicConfig(level=logging.INFO)

MODEL_PATH = os.getenv("MODEL_PATH", "/artifacts/model.pkl")
MODEL_VERSION = os.getenv("MODEL_VERSION", "unknown")

# Порядок и набор признаков должны совпадать с обучением
FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
    "neighbourhood_cleansed",
    "property_type",
    "room_type",
]

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Модель грузится один раз при старте, с понятной ошибкой
    try:
        with open(MODEL_PATH, "rb") as f:
            state["pipeline"] = pickle.load(f)
        logger.info("Model loaded from %s", MODEL_PATH)
    except FileNotFoundError:
        logger.exception("Model file not found: %s", MODEL_PATH)
        raise
    yield
    state.clear()


app = FastAPI(
    title="Airbnb Price Prediction",
    version="1.0.0",
    lifespan=lifespan,
)


class Listing(BaseModel):
    latitude: Annotated[float, Field(ge=-90, le=90)]
    longitude: Annotated[float, Field(ge=-180, le=180)]
    accommodates: Annotated[int, Field(ge=1, le=50)]
    bathrooms: Annotated[float, Field(ge=0, le=50)]
    bedrooms: Annotated[float, Field(ge=0, le=50)]
    beds: Annotated[float, Field(ge=0, le=50)]
    minimum_nights: Annotated[int, Field(ge=1, le=1125)]
    neighbourhood_cleansed: Annotated[str, Field(min_length=1)]
    property_type: Annotated[str, Field(min_length=1)]
    room_type: Annotated[str, Field(min_length=1)]

    model_config = {
        "json_schema_extra": {
            "example": {
                "latitude": 52.37,
                "longitude": 4.89,
                "accommodates": 2,
                "bathrooms": 1.0,
                "bedrooms": 1.0,
                "beds": 1.0,
                "minimum_nights": 2,
                "neighbourhood_cleansed": "De Pijp - Rivierenbuurt",
                "property_type": "Entire rental unit",
                "room_type": "Entire home/apt",
            }
        }
    }


class Prediction(BaseModel):
    predicted_price: float
    model_version: str


class BatchRequest(BaseModel):
    listings: Annotated[list[Listing], Field(min_length=1, max_length=1000)]


class BatchPrediction(BaseModel):
    predicted_prices: list[float]
    model_version: str


def _predict(listings: list[Listing]) -> list[float]:
    X = pd.DataFrame([l.model_dump() for l in listings])[FEATURES]
    try:
        preds = state["pipeline"].predict(X)
    except Exception:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail="Prediction failed")
    return [float(p) for p in preds]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "pipeline" in state}


# Обычный def (не async): sklearn блокирующий, FastAPI запустит его в threadpool
@app.post("/predict", response_model=Prediction)
def predict(listing: Listing):
    price = _predict([listing])[0]
    return Prediction(predicted_price=price, model_version=MODEL_VERSION)


@app.post("/predict/batch", response_model=BatchPrediction)
def predict_batch(req: BatchRequest):
    return BatchPrediction(
        predicted_prices=_predict(req.listings),
        model_version=MODEL_VERSION,
    )
