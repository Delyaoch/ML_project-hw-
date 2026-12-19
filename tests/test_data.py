from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import train


def test_read_s3_csv():
    """Чтение CSV через имитацию клиента S3."""
    body = BytesIO(b"listing_id,price\n001,100\n002,150\n")
    client = Mock()
    client.get_object.return_value = {"Body": body}

    data = train.read_s3_csv(client, train.S3_BUCKET, train.S3_KEY)

    client.get_object.assert_called_once_with(
        Bucket="mlops26-course-bucket",
        Key="prepared/listings.csv",
    )
    assert data.shape == (2, 2)
    assert data["listing_id"].tolist() == ["001", "002"]
    assert data["price"].tolist() == [100, 150]
    assert body.closed


def test_clean_listings(sample_listings):
    """Некорректная цена удаляется, исходные данные не изменяются."""
    data = sample_listings.copy()
    data["price"] = data["price"].astype(float)
    data.loc[0, "price"] = 0
    data.loc[1, "price"] = -10
    data.loc[2, "price"] = np.nan
    data.loc[3, "price"] = np.inf

    cleaned = train.clean_listings(data)

    assert len(cleaned) == 5
    assert (cleaned["price"] > 0).all()
    assert np.isfinite(cleaned["price"]).all()
    assert pd.api.types.is_datetime64_any_dtype(cleaned["snapshot_date"])
    assert data.loc[0, "price"] == 0
    assert isinstance(data.loc[0, "snapshot_date"], str)


def test_split_by_snapshot(sample_listings):
    data = train.clean_listings(sample_listings)
    splits = train.split_by_snapshot(data)

    for (X, y), date, expected_prices in zip(
        splits,
        [train.TRAIN_DATE, train.VAL_DATE, train.TEST_DATE],
        [[100, 150, 200], [110, 160, 210], [120, 170, 220]],
    ):
        assert list(X.columns) == train.FEATURES
        assert X.shape == (3, 10)
        assert y.tolist() == expected_prices
        assert (data.loc[X.index, "snapshot_date"] == date).all()
        assert X.index.equals(y.index)

    assert len(data) == 9  # Повторы listing_id между датами сохранены.


def test_split_rejects_missing_snapshot(sample_listings):
    data = train.clean_listings(sample_listings)
    data = data.loc[data["snapshot_date"] != train.TEST_DATE]

    with pytest.raises(ValueError, match="Unexpected snapshot dates"):
        train.split_by_snapshot(data)
