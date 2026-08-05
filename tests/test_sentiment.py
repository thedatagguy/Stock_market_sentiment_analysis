"""Trading-day attribution -- the sentiment fix."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.sentiment.aggregate import aggregate_daily, assign_trading_day
from src.sentiment.score import clean_tweet


def test_weekend_tweets_roll_to_next_session(trading_calendar):
    """A Saturday tweet lands on Monday instead of vanishing.

    The original left-joined tweet dates onto trading dates, so every weekend
    tweet was silently dropped -- 18% of the AMZN corpus.
    """
    calendar = trading_calendar.to_numpy("datetime64[ns]")
    saturday = pd.Series([pd.Timestamp("2022-01-08 12:00", tz="UTC")])

    rolled = assign_trading_day(saturday, calendar, roll_forward=True)
    assert rolled.iloc[0] == pd.Timestamp("2022-01-10")  # the following Monday


def test_after_close_tweets_move_to_next_session(trading_calendar):
    """22:00 UTC is after the 16:00 ET close, so it informs the next session."""
    calendar = trading_calendar.to_numpy("datetime64[ns]")
    ts = pd.Series(
        [
            pd.Timestamp("2022-01-05 14:00", tz="UTC"),  # during the session
            pd.Timestamp("2022-01-05 22:00", tz="UTC"),  # after the close
        ]
    )
    assigned = assign_trading_day(ts, calendar, roll_forward=True)
    assert assigned.iloc[0] == pd.Timestamp("2022-01-05")
    assert assigned.iloc[1] == pd.Timestamp("2022-01-06")


def test_roll_forward_never_moves_a_tweet_earlier(trading_calendar):
    """Attribution may only push a tweet later -- earlier would leak."""
    calendar = trading_calendar.to_numpy("datetime64[ns]")
    rng = np.random.default_rng(0)
    ts = pd.Series(
        [pd.Timestamp("2022-01-03", tz="UTC") + pd.Timedelta(hours=int(h))
         for h in rng.integers(0, 24 * 100, 200)]
    )
    assigned = assign_trading_day(ts, calendar, roll_forward=True)
    valid = assigned.notna()
    tweet_day = ts.dt.tz_localize(None).dt.normalize()
    assert (assigned[valid].to_numpy() >= tweet_day[valid].to_numpy()).all()


def test_every_trading_day_gets_a_row(price_frame, scored_tweets):
    """No gaps and no NaNs -- quiet days are neutral, not forward-filled."""
    daily = aggregate_daily(scored_tweets, price_frame)
    assert len(daily) == len(price_frame)
    assert daily.isna().sum().sum() == 0
    # The fixture only tweets on the first 60 days, so quiet days must exist.
    assert (daily["sent_count"] == 0).any()


def test_clean_tweet_strips_noise_but_keeps_cashtags():
    cleaned = clean_tweet("$AMZN is mooning @elonmusk https://t.co/abc #bullish")
    assert "http" not in cleaned
    assert "@elonmusk" not in cleaned
    assert "AMZN" in cleaned
    assert "bullish" in cleaned


def test_clean_tweet_handles_non_strings():
    assert clean_tweet(None) == ""
    assert clean_tweet(float("nan")) == ""
