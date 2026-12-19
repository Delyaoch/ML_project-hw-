import pickle

import numpy as np

import train


def test_pipeline_predict(fitted_pipeline, sample_listings):
    """Проверяем пропуски и неизвестные категории на validation."""
    data = train.clean_listings(sample_listings)
    _, (X_val, _), _ = train.split_by_snapshot(data)

    predictions = fitted_pipeline.predict(X_val)

    assert predictions.shape == (len(X_val),)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_save_and_load_pipeline(fitted_pipeline, sample_listings, tmp_path):
    """Проверяем совпадение прогнозов после сериализации."""
    data = train.clean_listings(sample_listings)
    _, _, (X_test, _) = train.split_by_snapshot(data)
    model_path = tmp_path / "artifacts" / "model.pkl"

    train.save_pipeline(fitted_pipeline, model_path)
    assert model_path.is_file()

    with model_path.open("rb") as f:
        loaded_pipeline = pickle.load(f)

    np.testing.assert_allclose(
        fitted_pipeline.predict(X_test),
        loaded_pipeline.predict(X_test),
        rtol=1e-10,
        atol=1e-10,
    )
