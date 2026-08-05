"""Stage 1: raw CSVs -> validated, typed parquet for one ticker.

The source files are a static Kaggle export covering 2021-09-30 to 2022-09-29:
80,793 tweets and 6,300 ticker-days across 25 tickers.

This stage only validates the schema, normalises the two date representations,
and filters to the configured ticker. Keeping it dumb means a schema change
fails here rather than surfacing as a strange metric three stages later.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import DataParams, load_params, paths

logger = logging.getLogger(__name__)

TWEET_COLUMNS = ["Date", "Tweet", "Stock Name", "Company Name"]
PRICE_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume", "Stock Name"]


def _require_columns(df: pd.DataFrame, expected: list[str], source: str) -> None:
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"{source} is missing required column(s): {missing}")


def load_raw_tweets(path: str | Path) -> pd.DataFrame:
    """Read the tweet export, keeping the full UTC timestamp.

    The clock time is kept (not truncated to a date) because the sentiment stage
    needs it to decide which trading session a tweet belongs to.
    """
    df = pd.read_csv(path)
    _require_columns(df, TWEET_COLUMNS, str(path))

    df = df.rename(columns={"Stock Name": "ticker", "Tweet": "text"})
    df["timestamp"] = pd.to_datetime(df["Date"], utc=True, format="mixed")
    df = df[["ticker", "timestamp", "text"]]

    before = len(df)
    df = df.dropna(subset=["text", "ticker", "timestamp"])
    df = df[df["text"].str.strip().astype(bool)]
    if before != len(df):
        logger.info("dropped %d tweet rows with empty text/ticker/timestamp", before - len(df))

    return df.reset_index(drop=True)


def load_raw_prices(path: str | Path) -> pd.DataFrame:
    """Read the OHLCV export.

    `Adj Close` is dropped: over this one-year window it is either identical to
    `Close` or a constant rescaling of it, so keeping both would hand the model
    two near-collinear columns for the same thing.
    """
    df = pd.read_csv(path)
    _require_columns(df, PRICE_COLUMNS, str(path))

    df = df.rename(
        columns={
            "Stock Name": "ticker", "Open": "open", "High": "high",
            "Low": "low", "Close": "close", "Volume": "volume",
        }
    )
    df["date"] = pd.to_datetime(df["Date"]).dt.normalize()
    df = df[["ticker", "date", "open", "high", "low", "close", "volume"]]

    numeric = ["open", "high", "low", "close", "volume"]
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=numeric + ["date", "ticker"])
    df = df[df["close"] > 0]

    return df.sort_values("date", kind="mergesort").reset_index(drop=True)


def run_ingestion(params: DataParams | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read both CSVs, filter to the configured ticker, write parquet."""
    params = params or load_params()["data"]
    paths.ensure_dirs()

    tweets = load_raw_tweets(paths.raw_tweets)
    prices = load_raw_prices(paths.raw_prices)

    for name, frame in (("tweets", tweets), ("prices", prices)):
        if params.ticker not in set(frame["ticker"]):
            raise ValueError(f"ticker {params.ticker!r} not present in {name}")

    tweets = tweets[tweets["ticker"] == params.ticker].reset_index(drop=True)
    prices = prices[prices["ticker"] == params.ticker].reset_index(drop=True)

    tweets.to_parquet(paths.tweets_parquet, index=False)
    prices.to_parquet(paths.prices_parquet, index=False)

    logger.info(
        "ingested %s: %d tweets, %d trading days (%s -> %s)",
        params.ticker, len(tweets), len(prices),
        prices["date"].min().date(), prices["date"].max().date(),
    )
    return tweets, prices
