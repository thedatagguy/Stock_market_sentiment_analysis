"""Stage 2: tweets parquet -> daily sentiment panel."""

from __future__ import annotations

import logging

import pandas as pd

from src.config import SentimentParams, load_params, paths
from src.sentiment.aggregate import aggregate_daily
from src.sentiment.score import score_tweets

logger = logging.getLogger(__name__)


def run_sentiment(params: SentimentParams | None = None) -> pd.DataFrame:
    params = params or load_params()["sentiment"]
    paths.ensure_dirs()

    tweets = pd.read_parquet(paths.tweets_parquet)
    prices = pd.read_parquet(paths.prices_parquet)

    scored = score_tweets(tweets)
    daily = aggregate_daily(scored, prices, roll_forward=params.roll_to_next_trading_day)

    daily.to_parquet(paths.daily_sentiment, index=False)
    logger.info("wrote %s (%d rows)", paths.daily_sentiment, len(daily))
    return daily
