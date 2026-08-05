"""Sequence models in PyTorch.

Why PyTorch when the original was TensorFlow: FinBERT already pulls torch in, so
this costs no new dependency, and the TF code as written no longer runs at all
(`keras.utils.vis_utils`, `Adam(lr=)`, `df.T.iteritems()`).

Two things every model here does that the original did not:

  Y-STANDARDISATION. Daily log returns live around +/-0.03, so raw MSE lands
  near 1e-4 and the gradients are numerically tiny. The target is standardised
  using TRAIN-fold statistics only, and predictions are inverse-transformed
  back. Fitting those statistics on train alone is the leak the original made
  with its MinMaxScaler, which it fit on train and test together.

  EARLY STOPPING on an inner validation split carved out of the training fold.
  The original trained a fixed 500 epochs with no validation at all, so it had
  no way to know it had stopped learning by epoch 50.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.features.windows import WindowedData
from src.models.base import Model

logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    """Make a run reproducible. Called at the start of every fit."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class TargetScaler:
    """Standardise y with train-fold statistics only.

    Deliberately not sklearn's StandardScaler: making this a visible five-line
    object is the point, since fitting it on the wrong rows is the single most
    common source of silent leakage in time-series work.
    """

    mean: float = 0.0
    std: float = 1.0

    def fit(self, y: np.ndarray) -> TargetScaler:
        self.mean = float(np.mean(y))
        std = float(np.std(y))
        # A constant target would make this a divide-by-zero; 1.0 degrades to
        # a plain mean-shift rather than producing NaNs.
        self.std = std if std > 1e-12 else 1.0
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        return (y - self.mean) / self.std

    def inverse(self, y: np.ndarray) -> np.ndarray:
        return y * self.std + self.mean


class GRUNet(nn.Module):
    """GRU encoder -> single scalar (next-day standardised log return)."""

    def __init__(self, n_features: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            # PyTorch ignores dropout on a 1-layer GRU (and warns); apply it to
            # the head instead so the parameter still does something.
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class GRUModel(Model):
    """Small GRU regressor.

    ~50k parameters at the default hidden_size=64, against the original's stacked
    1024/512/256/128/64 LSTM at roughly 8.4M -- on ~200 training windows. A model
    with tens of thousands of times more parameters than samples can only
    memorise. Included as the non-adversarial comparison for the GAN: the GAN's
    generator is the same kind of network, so the difference between them is what
    the adversarial training is worth.
    """

    name = "gru"
    requires_scaling = True

    def __init__(
        self,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2,
        epochs: int = 60,
        batch_size: int = 64,
        learning_rate: float = 1e-3,
        early_stopping_patience: int = 10,
        random_state: int = 42,
    ) -> None:
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.early_stopping_patience = early_stopping_patience
        self.random_state = random_state

        self.net_: GRUNet | None = None
        self.y_scaler_ = TargetScaler()
        self.best_epoch_: int = 0

    def fit(self, train: WindowedData, val: WindowedData | None = None) -> GRUModel:
        seed_everything(self.random_state)
        device = get_device()

        self.y_scaler_.fit(train.y)
        X = torch.tensor(train.X, dtype=torch.float32)
        y = torch.tensor(self.y_scaler_.transform(train.y), dtype=torch.float32)
        loader = DataLoader(
            TensorDataset(X, y), batch_size=self.batch_size, shuffle=True, drop_last=False
        )

        self.net_ = GRUNet(train.n_features, self.hidden_size, self.num_layers, self.dropout)
        self.net_.to(device)
        optimiser = torch.optim.Adam(self.net_.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()

        has_val = val is not None and len(val) > 0
        if has_val:
            Xv = torch.tensor(val.X, dtype=torch.float32).to(device)
            yv = torch.tensor(self.y_scaler_.transform(val.y), dtype=torch.float32).to(device)

        best_loss, best_state, since_improved = float("inf"), None, 0

        for epoch in range(self.epochs):
            self.net_.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimiser.zero_grad()
                loss = criterion(self.net_(xb), yb)
                loss.backward()
                # Recurrent nets on noisy financial targets occasionally produce
                # an exploding step; clipping keeps one bad batch from wrecking
                # the run.
                nn.utils.clip_grad_norm_(self.net_.parameters(), max_norm=1.0)
                optimiser.step()

            if not has_val:
                continue

            self.net_.eval()
            with torch.no_grad():
                val_loss = float(criterion(self.net_(Xv), yv))
            if val_loss < best_loss - 1e-6:
                best_loss, since_improved = val_loss, 0
                best_state = copy.deepcopy(self.net_.state_dict())
                self.best_epoch_ = epoch
            else:
                since_improved += 1
                if since_improved >= self.early_stopping_patience:
                    logger.debug("gru early stop at epoch %d (best %d)", epoch, self.best_epoch_)
                    break

        if best_state is not None:
            self.net_.load_state_dict(best_state)
        return self

    def predict(self, data: WindowedData) -> np.ndarray:
        if self.net_ is None:
            raise RuntimeError("fit() must be called before predict()")
        device = get_device()
        self.net_.eval()
        with torch.no_grad():
            X = torch.tensor(data.X, dtype=torch.float32).to(device)
            scaled = self.net_(X).cpu().numpy()
        return self.y_scaler_.inverse(scaled).astype(np.float64)
