"""Model interface and metric behaviour."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    directional_accuracy,
    evaluate_predictions,
    price_rmse,
)
from src.features.windows import WindowedData
from src.models.registry import build_model, model_factories


@pytest.fixture
def toy_data() -> WindowedData:
    """Autocorrelated returns, so a model has something learnable to find."""
    rng = np.random.default_rng(3)
    n, window, n_features = 200, 5, 3
    r = np.zeros(n + window)
    for t in range(1, len(r)):
        r[t] = 0.3 * r[t - 1] + rng.normal(0, 0.01)

    X = np.zeros((n, window, n_features), dtype=np.float32)
    for i in range(n):
        X[i, :, 0] = r[i : i + window]  # ret_1 occupies index 0
        X[i, :, 1] = rng.normal(size=window)
        X[i, :, 2] = rng.normal(size=window)

    return WindowedData(
        X=X,
        y=r[window : window + n].astype(np.float32),
        dates=pd.date_range("2022-01-03", periods=n, freq="B").to_numpy("datetime64[ns]"),
        close=np.full(n, 150.0),
        feature_names=["ret_1", "f2", "f3"],
    )


@pytest.mark.parametrize("name", ["gru", "gan"])
def test_model_fits_and_predicts_right_shape(toy_data, name):
    config = {"epochs": 3, "batch_size": 64, "early_stopping_patience": 2}
    model = build_model(name, config, random_state=0)
    preds = model.fit(toy_data, toy_data).predict(toy_data)
    assert preds.shape == (len(toy_data),)
    assert np.isfinite(preds).all()


def test_model_factories_builds_fresh_instances():
    """Each call must return a NEW model, or fold k's weights leak into k+1."""
    factories = model_factories({"gru": {"epochs": 1}}, random_state=0)
    assert [name for name, _ in factories] == ["gru"]
    _, factory = factories[0]
    assert factory() is not factory()


def test_gan_requires_ret_1_feature(toy_data):
    broken = WindowedData(
        X=toy_data.X, y=toy_data.y, dates=toy_data.dates,
        close=toy_data.close, feature_names=["a", "b", "c"],
    )
    with pytest.raises(ValueError, match="ret_1"):
        build_model("gan", {"epochs": 1}).fit(broken)


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="unknown model"):
        build_model("transformer")


def test_directional_accuracy_ignores_flat_days():
    y_true = np.array([0.01, -0.01, 0.0])
    y_pred = np.array([0.5, -0.5, 99.0])  # third day has no direction to miss
    assert directional_accuracy(y_true, y_pred) == pytest.approx(1.0)


def test_directional_accuracy_is_undefined_for_an_abstaining_model():
    """Predicting 0 is no call at all -- that is NaN, not 0.0."""
    assert np.isnan(directional_accuracy(np.array([0.01, -0.02, 0.03]), np.zeros(3)))


def test_price_rmse_reconstructs_from_returns():
    """A perfect return prediction gives zero dollar error, at any price level."""
    close = np.array([100.0, 250.0])
    y = np.array([0.01, -0.02])
    assert price_rmse(y, y, close) == pytest.approx(0.0, abs=1e-9)


def test_price_rmse_scales_with_price():
    """The same return error costs more dollars on a more expensive stock."""
    y_true, y_pred = np.array([0.01]), np.array([0.02])
    assert price_rmse(y_true, y_pred, np.array([300.0])) > price_rmse(
        y_true, y_pred, np.array([100.0])
    )


def test_evaluate_predictions_reports_every_metric(toy_data):
    metrics = evaluate_predictions(toy_data.y, toy_data.y, toy_data.close)
    for key in ("rmse_return", "mae_return", "directional_accuracy", "price_rmse", "n_samples"):
        assert key in metrics
