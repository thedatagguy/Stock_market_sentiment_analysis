"""Typed views over params.yaml.

Frozen dataclasses so a stage cannot mutate config mid-run and drift from what
MLflow logged. Defaults mirror params.yaml; the file is the runtime source of
truth, and the defaults exist so tests can build a params object without it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

import yaml

logger = logging.getLogger(__name__)

DEFAULT_PARAMS_PATH = Path("params.yaml")


@dataclass(frozen=True)
class DataParams:
    ticker: str = "AMZN"


@dataclass(frozen=True)
class SentimentParams:
    roll_to_next_trading_day: bool = True


@dataclass(frozen=True)
class FeatureParams:
    window_size: int = 10
    horizon: int = 1
    ma_windows: list[int] = field(default_factory=lambda: [7, 20])
    rsi_period: int = 14
    bollinger_period: int = 20
    bollinger_std: float = 2.0
    momentum_periods: list[int] = field(default_factory=lambda: [5, 10])
    volatility_period: int = 10
    volume_ma_period: int = 20
    warmup_days: int = 25

    def __post_init__(self) -> None:
        # A short warm-up leaves NaN indicators in the first surviving rows.
        longest = max([*self.ma_windows, self.bollinger_period, self.rsi_period,
                       *self.momentum_periods, self.volatility_period, self.volume_ma_period])
        if self.warmup_days < longest:
            raise ValueError(
                f"warmup_days={self.warmup_days} is shorter than the longest "
                f"indicator lookback ({longest})"
            )


@dataclass(frozen=True)
class TrainingParams:
    n_folds: int = 5
    test_days: int = 20
    min_train_days: int = 80
    random_state: int = 42
    models: dict[str, dict[str, Any]] = field(default_factory=dict)


T = TypeVar("T")

_SECTIONS: dict[str, type] = {
    "data": DataParams,
    "sentiment": SentimentParams,
    "features": FeatureParams,
    "training": TrainingParams,
}


def _build(cls: type[T], section: dict[str, Any]) -> T:
    """Instantiate a params dataclass, ignoring unknown YAML keys."""
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in section.items() if k in known})


def load_params(path: str | Path = DEFAULT_PARAMS_PATH) -> dict[str, Any]:
    """Load all sections of params.yaml as typed dataclasses."""
    p = Path(path)
    if not p.exists():
        logger.warning("params file %s not found; using defaults", p)
        raw: dict[str, Any] = {}
    else:
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}

    return {name: _build(cls, raw.get(name) or {}) for name, cls in _SECTIONS.items()}
