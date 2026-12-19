import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api
import train


@pytest.fixture
def listing(sample_listings):
    row = sample_listings.iloc[1]
    return {
        "latitude": float(row["latitude"]),
        "longitude": float(row["longitude"]),
        "accommodates": int(row["accommodates"]),
        "bathrooms": float(row["bathrooms"]),
        "bedrooms": float(row["bedrooms"]),
        "beds": float(row["beds"]),
        "minimum_nights": int(row["minimum_nights"]),
        "neighbourhood_cleansed": row["neighbourhood_cleansed"],
        "property_type": row["property_type"],
        "room_type": row["room_type"],
    }


@pytest.fixture
def client(fitted_pipeline, tmp_path, monkeypatch):
    """API использует тестовую модель, а не модель из Docker volume."""
    model_path = tmp_path / "model.pkl"
    train.save_pipeline(fitted_pipeline, model_path)

    monkeypatch.setattr(api, "MODEL_PATH", str(model_path))
    monkeypatch.setattr(api, "MODEL_VERSION", "test")

    with TestClient(api.app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict(client, listing, fitted_pipeline):
    response = client.post("/predict", json=listing)
    assert response.status_code == 200

    expected = fitted_pipeline.predict(pd.DataFrame([listing])[train.FEATURES])[0]
    result = response.json()

    assert result["predicted_price"] == pytest.approx(float(expected))
    assert result["model_version"] == "test"


def test_invalid_listing(client, listing):
    invalid_listing = {**listing, "accommodates": 0}
    response = client.post("/predict", json=invalid_listing)
    assert response.status_code == 422


def test_batch_predict(client, listing, fitted_pipeline):
    listings = [listing, {**listing, "accommodates": 3}]
    response = client.post("/predict/batch", json={"listings": listings})
    assert response.status_code == 200

    expected = fitted_pipeline.predict(pd.DataFrame(listings)[train.FEATURES])
    result = response.json()

    assert result["predicted_prices"] == pytest.approx(expected.tolist())
    assert result["model_version"] == "test"
