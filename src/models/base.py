"""The interface both models implement.

The GRU and the GAN go through the same `fit`/`predict`, so the walk-forward
runner cannot accidentally give one of them a privilege the other doesn't have.

Models receive `WindowedData` rather than raw arrays so they can use the
(n_samples, window, features) shape directly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from src.features.windows import WindowedData


class Model(ABC):
    """Fit on one fold's training window, predict next-day log returns."""

    #: Shown in reports and used as the MLflow run name.
    name: str = "model"

    #: True when the model needs feature scaling. The runner fits the scaler on
    #: the TRAIN fold only, then applies it to validation and test.
    requires_scaling: bool = True

    @abstractmethod
    def fit(self, train: WindowedData, val: WindowedData | None = None) -> Model:
        """Fit on `train`. `val` is an inner split for early stopping, never the test fold."""

    @abstractmethod
    def predict(self, data: WindowedData) -> np.ndarray:
        """Predicted next-day log return, shape (len(data),)."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"
