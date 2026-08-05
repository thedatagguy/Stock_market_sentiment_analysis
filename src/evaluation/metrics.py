"""Scoring, computed on returns.

`price_rmse` is reconstructed back into dollars so results stay comparable to the
original notebook's $3.87, but the model is trained and judged on returns --
predicting a price level from a window that already contains that level rewards
copying the last value, which RMSE on levels cannot distinguish from skill.
"""

from __future__ import annotations

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Share of up/down calls the model got right. 0.5 is a coin flip.

    Days where the model predicts exactly zero are excluded -- that is an
    abstention, not a wrong call.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    called = (y_true != 0) & (y_pred != 0)
    if not called.any():
        return float("nan")
    return float((np.sign(y_true[called]) == np.sign(y_pred[called])).mean())


def price_rmse(y_true: np.ndarray, y_pred: np.ndarray, close: np.ndarray) -> float:
    """RMSE in dollars: close * exp(predicted log return) vs the realised close."""
    close = np.asarray(close, dtype=np.float64)
    actual = close * np.exp(np.asarray(y_true, dtype=np.float64))
    predicted = close * np.exp(np.asarray(y_pred, dtype=np.float64))
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def evaluate_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, close: np.ndarray
) -> dict[str, float]:
    """Full metric bundle for one model on one fold."""
    return {
        "rmse_return": rmse(y_true, y_pred),
        "mae_return": mae(y_true, y_pred),
        "directional_accuracy": directional_accuracy(y_true, y_pred),
        "price_rmse": price_rmse(y_true, y_pred, close),
        "n_samples": float(len(y_true)),
    }
