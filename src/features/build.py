"""Stage 3: prices + daily sentiment -> supervised feature panel.

Output is one row per trading day with the technical features, the sentiment
features, `close` (kept for price reconstruction, not used as a feature), and
`target` -- the next-day log return.

Predicting the RETURN rather than the closing price is the change that makes the
evaluation meaningful. The original predicted the next close from a window that
already contained today's close, so "copy the last value" was a near-optimal
solution and RMSE mostly measured how well the network learned to copy. In
return space that strategy scores exactly zero.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import FeatureParams, load_params, paths
from src.features.technical import TECHNICAL_FEATURES, build_technical_features

logger = logging.getLogger(__name__)

ID_COLUMNS = ["date"]
SUPPORT_COLUMNS = ["close"]
TARGET_COLUMN = "target"

SENTIMENT_FEATURES = ["sent_mean", "sent_std", "sent_count", "sent_mean_chg"]

FEATURE_COLUMNS = TECHNICAL_FEATURES + SENTIMENT_FEATURES


def add_target(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Next-`horizon`-day log return of close.

    shift(-horizon) looks forward, which is what a target should do and the only
    place in the codebase where that is allowed.
    """
    out = df.copy()
    out[TARGET_COLUMN] = np.log(out["close"].shift(-horizon) / out["close"])
    return out


def build_panel(
    prices: pd.DataFrame, sentiment: pd.DataFrame, params: FeatureParams
) -> pd.DataFrame:
    """Assemble the feature panel."""
    feat = build_technical_features(
        prices,
        ma_windows=params.ma_windows,
        rsi_period=params.rsi_period,
        bollinger_period=params.bollinger_period,
        bollinger_std=params.bollinger_std,
        momentum_periods=params.momentum_periods,
        volatility_period=params.volatility_period,
        volume_ma_period=params.volume_ma_period,
    )
    feat = add_target(feat, params.horizon)

    panel = feat.merge(sentiment, on="date", how="left").sort_values("date", kind="mergesort")

    # Sentiment level is heavily autocorrelated; the day-over-day change is where
    # new information shows up, so give the model both.
    panel["sent_mean_chg"] = panel["sent_mean"].diff()

    # Drop the warm-up head (indicators still filling) and the tail row whose
    # target reaches past the end of the series.
    panel = panel.iloc[params.warmup_days :]
    panel = panel.dropna(subset=[TARGET_COLUMN])

    panel = panel[ID_COLUMNS + SUPPORT_COLUMNS + FEATURE_COLUMNS + [TARGET_COLUMN]]

    # Any NaN surviving the warm-up is a bug in an indicator's lookback, not
    # something to quietly impute.
    n_nan = int(panel[FEATURE_COLUMNS].isna().sum().sum())
    if n_nan:
        offenders = panel[FEATURE_COLUMNS].isna().sum()
        raise ValueError(
            f"{n_nan} NaNs remain after a {params.warmup_days}-day warm-up: "
            f"{offenders[offenders > 0].to_dict()}"
        )

    return panel.reset_index(drop=True)


def run_features(params: FeatureParams | None = None) -> pd.DataFrame:
    params = params or load_params()["features"]
    paths.ensure_dirs()

    prices = pd.read_parquet(paths.prices_parquet)
    sentiment = pd.read_parquet(paths.daily_sentiment)

    panel = build_panel(prices, sentiment, params)
    panel.to_parquet(paths.feature_panel, index=False)

    logger.info(
        "feature panel: %d rows, %d features -> %s",
        len(panel), len(FEATURE_COLUMNS), paths.feature_panel,
    )
    return panel
