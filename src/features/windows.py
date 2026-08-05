"""Turn the tidy panel into supervised rolling windows.

Each sample is anchored to a DECISION DATE -- the last day inside the window.
Everything in the window is known at that day's close, and the target is the
return from that close to the next. Carrying the decision date (and the close on
it) alongside X and y lets the CV split by date and lets evaluation reconstruct a
price from a predicted return.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.build import FEATURE_COLUMNS, TARGET_COLUMN

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WindowedData:
    """Model-ready arrays plus the metadata needed to split and score them."""

    X: np.ndarray  # (n_samples, window_size, n_features)
    y: np.ndarray  # (n_samples,) next-day log return
    dates: np.ndarray  # (n_samples,) decision date -- last day in the window
    close: np.ndarray  # (n_samples,) close on the decision date
    feature_names: list[str]

    def __len__(self) -> int:
        return len(self.y)

    @property
    def n_features(self) -> int:
        return self.X.shape[2]

    def subset(self, mask: np.ndarray) -> WindowedData:
        return WindowedData(
            X=self.X[mask],
            y=self.y[mask],
            dates=self.dates[mask],
            close=self.close[mask],
            feature_names=self.feature_names,
        )


def make_windows(
    panel: pd.DataFrame, window_size: int, feature_columns: list[str] | None = None
) -> WindowedData:
    """Build rolling windows over the panel."""
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")

    columns = feature_columns or FEATURE_COLUMNS
    ordered = panel.sort_values("date", kind="mergesort")
    n_rows = len(ordered)
    if n_rows < window_size:
        raise ValueError(f"panel has {n_rows} rows, fewer than window_size={window_size}")

    values = ordered[columns].to_numpy(dtype=np.float32)
    targets = ordered[TARGET_COLUMN].to_numpy(dtype=np.float32)

    n_windows = n_rows - window_size + 1
    idx = np.arange(n_windows)[:, None] + np.arange(window_size)[None, :]
    end = np.arange(window_size - 1, n_rows)  # decision day of each window

    data = WindowedData(
        X=values[idx],
        y=targets[end],
        dates=ordered["date"].to_numpy()[end],
        close=ordered["close"].to_numpy(dtype=np.float64)[end],
        feature_names=list(columns),
    )
    logger.info("windowed: %d samples, window=%d, %d features",
                len(data), window_size, data.n_features)
    return data
