"""Walk-forward (rolling-origin) cross-validation.

Two properties this buys over a single tail holdout:

MANY FOLDS. Twenty points of a noisy daily series carries huge error bars, so one
number is mostly luck -- per-fold RMSE here spans $2.82 to $4.43. Five rolling
folds give a mean and a spread instead.

EMBARGO. The target for decision date t is the return from t to t+1, so a
training sample dated on the last training day has a target that lands on the
first test day. Dropping the final `horizon` days from each training window
removes that overlap.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from src.features.windows import WindowedData

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Fold:
    """One walk-forward fold, described by the days in each part."""

    index: int
    train_dates: np.ndarray
    val_dates: np.ndarray
    test_dates: np.ndarray

    def describe(self) -> str:
        def span(d: np.ndarray) -> str:
            if len(d) == 0:
                return "empty"
            lo = np.datetime_as_string(d.min(), unit="D")
            hi = np.datetime_as_string(d.max(), unit="D")
            return f"{lo}..{hi}"

        return (
            f"fold {self.index}: train {span(self.train_dates)} ({len(self.train_dates)}d) | "
            f"val {span(self.val_dates)} ({len(self.val_dates)}d) | "
            f"test {span(self.test_dates)} ({len(self.test_dates)}d)"
        )


def make_folds(
    dates: np.ndarray,
    n_folds: int = 5,
    test_days: int = 20,
    min_train_days: int = 80,
    val_days: int | None = None,
    horizon: int = 1,
) -> list[Fold]:
    """Build rolling-origin folds over the trading days.

    Fold k tests on the k-th block of `test_days` counting back from the end and
    trains on everything before it, minus the validation tail and the embargo.
    Training windows EXPAND, which is the realistic simulation: in production you
    retrain on all the history you have.

    The validation block is the tail of the training window and is used only for
    early stopping -- never the test fold.
    """
    unique_dates = np.unique(dates)
    n_dates = len(unique_dates)
    val_days = test_days if val_days is None else val_days

    folds: list[Fold] = []
    for k in range(n_folds):
        test_end = n_dates - (n_folds - 1 - k) * test_days
        test_start = test_end - test_days
        if test_start <= 0:
            logger.warning("fold %d has no room for a test block; skipped", k)
            continue

        val_end = test_start - horizon  # embargo
        val_start = val_end - val_days
        train_end = val_start - horizon

        if train_end < min_train_days:
            logger.warning(
                "fold %d would train on %d days (< min_train_days=%d); skipped",
                k, max(train_end, 0), min_train_days,
            )
            continue

        folds.append(
            Fold(
                index=k,
                train_dates=unique_dates[:train_end],
                val_dates=unique_dates[val_start:val_end],
                test_dates=unique_dates[test_start:test_end],
            )
        )

    if not folds:
        raise ValueError(
            f"no usable folds from {n_dates} trading days with n_folds={n_folds}, "
            f"test_days={test_days}, min_train_days={min_train_days}"
        )

    for fold in folds:
        logger.info(fold.describe())
    return folds


def split_by_dates(
    data: WindowedData, fold: Fold
) -> tuple[WindowedData, WindowedData, WindowedData]:
    """Slice windowed data into (train, val, test) using a fold's date sets."""
    train = data.subset(np.isin(data.dates, fold.train_dates))
    val = data.subset(np.isin(data.dates, fold.val_dates))
    test = data.subset(np.isin(data.dates, fold.test_dates))

    # Checked every fold: if this ever fires, a split bug has been introduced and
    # every metric downstream is meaningless.
    if len(train) and len(test):
        assert train.dates.max() < test.dates.min(), (
            f"temporal leak in fold {fold.index}: train reaches "
            f"{train.dates.max()} but test starts {test.dates.min()}"
        )
    return train, val, test
