"""Shared fixtures. Synthetic data only -- tests must not need the real CSVs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config.params import FeatureParams

RNG_SEED = 7


@pytest.fixture
def trading_calendar() -> pd.DatetimeIndex:
    """120 business days, so weekends exist and can be tested against."""
    return pd.bdate_range("2022-01-03", periods=120, freq="C")


@pytest.fixture
def price_frame(trading_calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """One ticker's OHLCV on a business-day calendar."""
    rng = np.random.default_rng(RNG_SEED)
    steps = rng.normal(0.0005, 0.02, len(trading_calendar))
    close = 150.0 * np.exp(np.cumsum(steps))
    return pd.DataFrame(
        {
            "date": trading_calendar,
            "open": close * (1 + rng.normal(0, 0.003, len(close))),
            "high": close * (1 + np.abs(rng.normal(0, 0.006, len(close)))),
            "low": close * (1 - np.abs(rng.normal(0, 0.006, len(close)))),
            "close": close,
            "volume": rng.integers(1_000_000, 9_000_000, len(close)).astype(float),
        }
    )


@pytest.fixture
def scored_tweets(trading_calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Tweets at pre-close, post-close, and weekend timestamps."""
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for day in trading_calendar[:60]:
        for hour in (14, 22):  # 14:00 UTC pre-close, 22:00 UTC post-close
            rows.append(
                {
                    "timestamp": pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=hour),
                    "text": "test tweet",
                    "score": float(rng.uniform(-1, 1)),
                }
            )
    # A Saturday, which has no session and must roll to Monday.
    rows.append(
        {
            "timestamp": pd.Timestamp("2022-01-08", tz="UTC") + pd.Timedelta(hours=12),
            "text": "weekend",
            "score": 0.9,
        }
    )
    return pd.DataFrame(rows)


@pytest.fixture
def feature_params() -> FeatureParams:
    return FeatureParams(window_size=5, horizon=1, warmup_days=25)
