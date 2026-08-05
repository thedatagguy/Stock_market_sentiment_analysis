"""Technical indicators.

Nothing here returns a price level. AMZN traded from $102 to $185 over this
window, so a raw MA7 or upper_band column mostly encodes "when in the year is
this" rather than anything about what happens next. Moving averages become
ratios to the current close, MACD is divided by close, Bollinger becomes %B, and
volume becomes a log ratio to its own average -- all stationary, all comparable
across the period.

Two definitions worth being careful about, since both are easy to get subtly
wrong:

  MACD      EMA_fast(Close) - EMA_slow(Close), both on the SAME series. Mixing
            Close and Open, or swapping fast and slow, inverts the sign
            convention and quietly changes what the indicator means.

  momentum  a return over a lookback, `log(close / close.shift(k))`. A log of the
            price itself is not momentum -- it is a monotone transform of the
            target.

Every function uses only backward-looking windows, so they are causal by
construction -- asserted in tests/test_features.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# MACD's conventional periods. Not exposed in params.yaml because they are a
# definition, not a tunable: "MACD" with other periods is a different indicator.
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9


def log_return(close: pd.Series, periods: int = 1) -> pd.Series:
    """Log return over `periods` days.

    Log rather than simple returns: they are additive across time, roughly
    symmetric around zero, and much closer to stationary than price levels --
    which is the property that makes pooling tickers legitimate at all.
    """
    return np.log(close / close.shift(periods))


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI, on a 0-1 scale.

    Wilder's smoothing is an EMA with alpha = 1/period (not 2/(period+1)), which
    is what `ewm(alpha=...)` gives us directly. Bounded by construction, so it
    needs no further normalisation.
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 1.0 - 1.0 / (1.0 + rs)
    # avg_loss == 0 means an unbroken run of gains -> RSI 100 (1.0 here).
    return out.where(avg_loss != 0.0, 1.0).where(avg_gain.notna())


def macd(close: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD line, signal line, and histogram -- all divided by close.

    Returns (macd, signal, histogram). Dividing by close is what makes this
    comparable between a $11 stock and a $500 one.
    """
    ema_fast = close.ewm(span=MACD_FAST, adjust=False).mean()
    ema_slow = close.ewm(span=MACD_SLOW, adjust=False).mean()
    line = (ema_fast - ema_slow) / close
    signal = line.ewm(span=MACD_SIGNAL, adjust=False).mean()
    return line, signal, line - signal


def bollinger(close: pd.Series, period: int = 20, n_std: float = 2.0) -> tuple[pd.Series, pd.Series]:
    """Bollinger %B and bandwidth.

    %B = (close - MA) / (n_std * SD) -- where the price sits inside its own
    band, so 0 is the middle and +/-1 are the bands. Feeding the raw upper and
    lower band levels instead would just be the moving average again with extra
    steps, and would carry price units.

    bandwidth = (2 * n_std * SD) / MA is a volatility-regime feature.
    """
    ma = close.rolling(period).mean()
    sd = close.rolling(period).std()
    pct_b = (close - ma) / (n_std * sd).replace(0.0, np.nan)
    bandwidth = (2.0 * n_std * sd) / ma
    return pct_b, bandwidth


def build_technical_features(
    df: pd.DataFrame,
    ma_windows: list[int],
    rsi_period: int,
    bollinger_period: int,
    bollinger_std: float,
    momentum_periods: list[int],
    volatility_period: int,
    volume_ma_period: int,
) -> pd.DataFrame:
    """Attach every technical feature to one ticker's OHLCV frame.

    Expects columns: date, open, high, low, close, volume -- sorted ascending.
    """
    out = df.sort_values("date", kind="mergesort").copy()
    close, volume = out["close"], out["volume"]

    out["ret_1"] = log_return(close, 1)

    for w in ma_windows:
        # Distance from the moving average, as a fraction. Mean-reversion signal.
        out[f"ma_ratio_{w}"] = close / close.rolling(w).mean() - 1.0

    for p in momentum_periods:
        out[f"momentum_{p}"] = log_return(close, p)

    line, signal, hist = macd(close)
    out["macd"] = line
    out["macd_signal"] = signal
    out["macd_hist"] = hist

    pct_b, bandwidth = bollinger(close, bollinger_period, bollinger_std)
    out["bb_pct"] = pct_b
    out["bb_width"] = bandwidth

    out["rsi"] = rsi(close, rsi_period)

    # Realised volatility of daily returns -- the regime the return lives in.
    out["volatility"] = out["ret_1"].rolling(volatility_period).std()

    # Volume relative to its own recent average. Raw volume is meaningless across
    # tickers (F trades ~10x AMZN's share count); the ratio is not.
    out["volume_ratio"] = np.log(
        volume / volume.rolling(volume_ma_period).mean().replace(0.0, np.nan)
    )

    # Intraday shape: how wide the day was, and where it closed within it.
    out["hl_range"] = (out["high"] - out["low"]) / close
    out["co_ratio"] = (close - out["open"]) / out["open"]

    return out


TECHNICAL_FEATURES: list[str] = [
    "ret_1",
    "ma_ratio_7",
    "ma_ratio_20",
    "momentum_5",
    "momentum_10",
    "macd",
    "macd_signal",
    "macd_hist",
    "bb_pct",
    "bb_width",
    "rsi",
    "volatility",
    "volume_ratio",
    "hl_range",
    "co_ratio",
]
