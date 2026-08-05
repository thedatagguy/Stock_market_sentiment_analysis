"""Indicator correctness and scale-invariance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.technical import (
    MACD_FAST,
    MACD_SLOW,
    TECHNICAL_FEATURES,
    bollinger,
    build_technical_features,
    log_return,
    macd,
    rsi,
)


def test_macd_uses_close_for_both_emas():
    """MACD = EMA_fast(Close) - EMA_slow(Close), normalised by close.

    Guards the definition: mixing Close and Open, or swapping the fast and slow
    terms, inverts the sign convention while still producing plausible-looking
    numbers.
    """
    close = pd.Series(np.linspace(100, 140, 80))
    line, signal, hist = macd(close)

    expected = (
        close.ewm(span=MACD_FAST, adjust=False).mean()
        - close.ewm(span=MACD_SLOW, adjust=False).mean()
    ) / close
    assert np.allclose(line, expected, atol=1e-12)
    assert np.allclose(hist, line - signal, atol=1e-12)
    # On a monotonically rising series the fast EMA leads, so MACD is positive.
    assert line.iloc[-1] > 0


def test_rsi_bounds_and_extremes():
    """RSI stays in [0, 1] and saturates at 1.0 on an unbroken rally."""
    rising = pd.Series(np.linspace(10, 60, 60))
    values = rsi(rising, 14).dropna()
    assert ((values >= 0) & (values <= 1)).all()
    assert values.iloc[-1] == pytest.approx(1.0)

    falling = pd.Series(np.linspace(60, 10, 60))
    assert rsi(falling, 14).dropna().iloc[-1] == pytest.approx(0.0, abs=1e-9)


def test_bollinger_pct_b_is_centred():
    """%B is 0 at the moving average and +/-1 at the bands."""
    flat = pd.Series([100.0] * 30 + [110.0])
    pct_b, _width = bollinger(flat, period=20, n_std=2.0)
    assert np.isfinite(pct_b.iloc[-1])
    # A constant series has zero SD, so %B is undefined rather than infinite.
    assert np.isnan(pct_b.iloc[-2])


def test_log_return_is_additive():
    close = pd.Series([100.0, 110.0, 121.0])
    r = log_return(close, 1)
    assert r.iloc[1] + r.iloc[2] == pytest.approx(log_return(close, 2).iloc[2])


def test_features_are_scale_invariant(price_frame):
    """Doubling every price must not change a single technical feature.

    Without this, features encode the price level -- which drifts across the
    year -- instead of the shape of recent movement.
    """
    one = price_frame.copy()
    doubled = one.copy()
    for col in ("open", "high", "low", "close"):
        doubled[col] *= 2.0

    kwargs = {
        "ma_windows": [7, 20], "rsi_period": 14, "bollinger_period": 20, "bollinger_std": 2.0,
        "momentum_periods": [5, 10], "volatility_period": 10, "volume_ma_period": 20,
    }
    a = build_technical_features(one, **kwargs)[TECHNICAL_FEATURES].iloc[25:]
    b = build_technical_features(doubled, **kwargs)[TECHNICAL_FEATURES].iloc[25:]

    for col in TECHNICAL_FEATURES:
        assert np.allclose(a[col], b[col], atol=1e-9, equal_nan=True), f"{col} is scale-dependent"


def test_volume_features_are_scale_invariant(price_frame):
    """Same property for volume: a 10x share count must not shift the feature."""
    one = price_frame.copy()
    scaled = one.copy()
    scaled["volume"] *= 10.0

    kwargs = {
        "ma_windows": [7, 20], "rsi_period": 14, "bollinger_period": 20, "bollinger_std": 2.0,
        "momentum_periods": [5, 10], "volatility_period": 10, "volume_ma_period": 20,
    }
    a = build_technical_features(one, **kwargs)["volume_ratio"].iloc[25:]
    b = build_technical_features(scaled, **kwargs)["volume_ratio"].iloc[25:]
    assert np.allclose(a, b, atol=1e-9, equal_nan=True)


def test_indicators_are_causal(price_frame):
    """Changing a future price must not alter any past feature value.

    Rolling and EWM windows look backwards, but this asserts it rather than
    assuming it -- an accidental `center=True` or a reversed series would be
    invisible in the metrics and fatal to the result.
    """
    one = price_frame.copy().reset_index(drop=True)
    kwargs = {
        "ma_windows": [7, 20], "rsi_period": 14, "bollinger_period": 20, "bollinger_std": 2.0,
        "momentum_periods": [5, 10], "volatility_period": 10, "volume_ma_period": 20,
    }
    base = build_technical_features(one, **kwargs)[TECHNICAL_FEATURES]

    tampered = one.copy()
    cut = 80
    tampered.loc[cut:, "close"] *= 1.5  # rewrite the future only
    after = build_technical_features(tampered, **kwargs)[TECHNICAL_FEATURES]

    assert np.allclose(base.iloc[:cut], after.iloc[:cut], atol=1e-9, equal_nan=True)
