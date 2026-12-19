import numpy as np
import pandas as pd
import pytest

import train


@pytest.fixture
def sample_listings():
    """Небольшой набор объявлений для трёх временных срезов."""
    rows = []
    for date, prices, area in [
        ("2026-03-21", [100, 150, 200], "Westminster"),
        ("2026-06-19", [110, 160, 210], "Camden"),
        ("2026-09-17", [120, 170, 220], "Camden"),
    ]:
        for i, price in enumerate(prices):
            rows.append({
                "listing_id": str(i + 1),
                "snapshot_date": date,
                "latitude": 51.50 + i * 0.01,
                "longitude": -0.12,
                "accommodates": i + 1,
                "bathrooms": np.nan if i == 0 else 1.0,
                "bedrooms": 1.0,
                "beds": 1.0,
                "minimum_nights": 2,
                "neighbourhood_cleansed": area,
                "property_type": "Entire rental unit",
                "room_type": "Entire home/apt",
                "price": price,
            })
    return pd.DataFrame(rows)


@pytest.fixture
def fitted_pipeline(sample_listings, monkeypatch):
    """Обучаем только несколько деревьев на трёх строках."""
    monkeypatch.setitem(train.RF_PARAMS, "n_estimators", 5)
    monkeypatch.setitem(train.RF_PARAMS, "n_jobs", 1)

    data = train.clean_listings(sample_listings)
    (X_train, y_train), _, _ = train.split_by_snapshot(data)
    pipeline = train.build_pipeline()
    pipeline.fit(X_train, y_train)
    return pipeline
