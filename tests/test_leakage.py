"""Leakage guards.

Each assertion here corresponds to a specific way the original notebook let the
future reach the past. If one fails, the reported numbers are meaningless.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.features.build import build_panel
from src.features.windows import WindowedData, make_windows
from src.sentiment.aggregate import aggregate_daily
from src.training.splits import make_folds, split_by_dates
from src.training.train import scale_windows


@pytest.fixture
def windowed(price_frame, scored_tweets, feature_params):
    sentiment = aggregate_daily(scored_tweets, price_frame)
    panel = build_panel(price_frame, sentiment, feature_params)
    return make_windows(panel, feature_params.window_size)


def test_train_never_reaches_test_dates(windowed):
    """No training sample may be dated on or after the first test day."""
    folds = make_folds(windowed.dates, n_folds=3, test_days=10, min_train_days=20, horizon=1)
    assert folds
    for fold in folds:
        train, val, test = split_by_dates(windowed, fold)
        assert train.dates.max() < test.dates.min()
        if len(val):
            assert val.dates.max() < test.dates.min()
            assert train.dates.max() < val.dates.min()


def test_embargo_removes_boundary_overlap(windowed):
    """The last training day's target must not land inside the test block."""
    folds = make_folds(windowed.dates, n_folds=3, test_days=10, min_train_days=20, horizon=1)
    unique = np.unique(windowed.dates)
    for fold in folds:
        gap = int(
            np.searchsorted(unique, fold.test_dates.min())
            - np.searchsorted(unique, fold.train_dates.max())
        )
        assert gap > 1, f"fold {fold.index} leaves only {gap} day(s) between train and test"


def test_scaler_fits_on_train_only(windowed):
    """Test-fold statistics must not influence the scaling.

    The original fit a MinMaxScaler on train+test together, so training features
    were normalised using the range of the period being predicted.
    """
    folds = make_folds(windowed.dates, n_folds=3, test_days=10, min_train_days=20, horizon=1)
    train, val, test = split_by_dates(windowed, folds[-1])
    strain, _sval, stest = scale_windows(train, val, test)

    n, w, f = strain.X.shape
    assert np.allclose(strain.X.reshape(n * w, f).mean(axis=0), 0.0, atol=1e-4)
    assert stest.X.shape[1:] == strain.X.shape[1:]


def test_scaling_ignores_test_contents(windowed):
    """Shifting the test block must not change the transform derived from train."""
    folds = make_folds(windowed.dates, n_folds=3, test_days=10, min_train_days=20, horizon=1)
    train, val, test = split_by_dates(windowed, folds[-1])

    _, _, scaled_a = scale_windows(train, val, test)
    perturbed = WindowedData(
        X=test.X + 5.0, y=test.y, dates=test.dates,
        close=test.close, feature_names=test.feature_names,
    )
    _, _, scaled_b = scale_windows(train, val, perturbed)

    n, w, f = train.X.shape
    train_std = train.X.reshape(n * w, f).std(axis=0)
    assert np.allclose(scaled_b.X - scaled_a.X, 5.0 / train_std, atol=1e-3)


def test_target_is_strictly_forward_looking(price_frame, scored_tweets, feature_params):
    """`target` must equal the next day's realised log return, and nothing else."""
    sentiment = aggregate_daily(scored_tweets, price_frame)
    panel = build_panel(price_frame, sentiment, feature_params)

    expected = np.log(panel["close"].shift(-1) / panel["close"])
    # The final row's target reaches past the panel and was dropped in build.
    assert np.allclose(panel["target"][:-1], expected[:-1], atol=1e-9)
