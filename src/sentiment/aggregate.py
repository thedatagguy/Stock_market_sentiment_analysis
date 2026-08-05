"""Per-tweet scores -> one sentiment row per trading day.

The fix that matters here is WHICH DAY a tweet belongs to. The original notebook
truncated the UTC timestamp to a date and left-joined onto trading dates, which
silently dropped every weekend and holiday tweet -- 18% of the AMZN corpus --
and attached after-hours tweets to a session that had already closed.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# US equity regular session closes 16:00 ET. The dataset is mostly EDT (UTC-4),
# so 20:00 UTC is the close. Being an hour off during EST only ever attributes a
# tweet LATER, never earlier, so it cannot leak.
MARKET_CLOSE_UTC_HOUR = 20


def assign_trading_day(
    timestamps: pd.Series, trading_days: np.ndarray, roll_forward: bool = True
) -> pd.Series:
    """Map tweet timestamps to the trading day whose feature row they belong in.

    A feature row for day t holds everything knowable by the close of day t, so
    its sentiment is built from tweets posted in (close of t-1, close of t].
    After-hours tweets roll to the next session; weekend tweets roll to Monday.

    `roll_forward=False` keeps the calendar date (the notebook's behaviour), and
    exists so the tests can show the difference.
    """
    ts = pd.to_datetime(timestamps, utc=True)

    if roll_forward:
        effective = ts.dt.normalize()
        effective = effective.where(
            ts.dt.hour < MARKET_CLOSE_UTC_HOUR, effective + pd.Timedelta(days=1)
        )
    else:
        effective = ts.dt.normalize()

    effective_naive = effective.dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    calendar = np.sort(np.asarray(trading_days, dtype="datetime64[ns]"))

    idx = np.searchsorted(calendar, effective_naive, side="left")
    valid = idx < len(calendar)

    out = np.full(len(effective_naive), np.datetime64("NaT"), dtype="datetime64[ns]")
    out[valid] = calendar[idx[valid]]

    dropped = int((~valid).sum())
    if dropped:
        logger.info("%d tweets fall past the last trading day and are dropped", dropped)

    return pd.Series(out, index=timestamps.index, name="date")


def aggregate_daily(
    scored_tweets: pd.DataFrame, prices: pd.DataFrame, roll_forward: bool = True
) -> pd.DataFrame:
    """Build the daily sentiment panel.

    Emits per trading day:
      sent_mean   average tweet sentiment
      sent_std    dispersion -- disagreement among posters
      sent_count  log1p(tweet count); raw counts run 1 to 227, so the log keeps
                  it on a usable scale, and it doubles as an attention proxy

    Every trading day gets a row. Quiet days are filled with 0 (neutral) rather
    than forward-filled, so no news reads as "no information" instead of "last
    week's mood, repeated".
    """
    calendar = np.sort(prices["date"].to_numpy(dtype="datetime64[ns]"))

    assigned = scored_tweets.assign(
        date=assign_trading_day(scored_tweets["timestamp"], calendar, roll_forward)
    ).dropna(subset=["date"])

    grouped = assigned.groupby("date").agg(
        sent_mean=("score", "mean"),
        sent_std=("score", "std"),
        count=("score", "size"),
    )

    daily = (
        grouped.reindex(pd.DatetimeIndex(calendar, name="date"))
        .fillna({"sent_mean": 0.0, "sent_std": 0.0, "count": 0.0})
        .reset_index()
    )
    daily["sent_count"] = np.log1p(daily["count"])
    daily = daily.drop(columns=["count"])

    logger.info(
        "aggregated %d trading days, %.1f%% with at least one tweet",
        len(daily),
        100.0 * (daily["sent_count"] > 0).mean(),
    )
    return daily
