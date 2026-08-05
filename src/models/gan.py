"""The forecasting GAN, rebuilt.

The original architecture is preserved in spirit: a recurrent generator emits the
next value, and a convolutional discriminator judges the generated value
CONCATENATED WITH RECENT HISTORY, so it scores whether the continuation is
plausible rather than whether the number looks real in isolation. That idea is
sound and it is why the GAN stays on the ladder.

The implementation had four defects. All four are fixed here, and all four
mattered:

1. DOUBLE SIGMOID.  The discriminator ended in `Dense(1, activation='sigmoid')`
   while the loss was `BinaryCrossentropy(from_logits=True)`, which applies
   sigmoid again. The effective output was squeezed into (0.5, 0.73), where BCE
   gradients are nearly flat. The training log is unambiguous: d_loss sat at
   1.386 and g_loss at 0.693 for all 500 epochs -- exactly 2*ln2 and ln2, the
   values you get when the discriminator outputs 0.5 on everything. It never
   learned, so the generator never received a useful adversarial signal.
   FIX: the discriminator emits raw logits; BCEWithLogitsLoss applies sigmoid
   once, internally.

2. NO RECONSTRUCTION TERM.  The generator was trained on pure adversarial loss.
   For a regression task that only asks "is this plausible?", never "is this
   correct?" -- a generator that emits realistic-looking noise wins.
   FIX: g_loss = adversarial + lambda_mse * MSE.

3. ONE GRADIENT STEP PER EPOCH.  `train_step` was called once per epoch on the
   entire 207-sample training set, so "500 epochs" meant 500 updates total.
   FIX: proper mini-batch loop.

4. MISSING FLATTEN.  Dense layers were applied to a 3-D conv output, so the
   discriminator emitted (batch, 1, 1) per-timestep scores instead of one score
   per sample.
   FIX: flatten before the head.

Also: ~8.4M generator parameters is replaced by ~35k, and training early-stops on
a validation split instead of running a fixed 500 epochs blind.
"""

from __future__ import annotations

import copy
import logging

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.features.windows import WindowedData
from src.models.base import Model
from src.models.neural import TargetScaler, get_device, seed_everything

logger = logging.getLogger(__name__)

# Index of the feature the discriminator uses as "recent history of the target".
RETURN_FEATURE = "ret_1"


class Generator(nn.Module):
    """GRU -> scalar. Same role as the original's LSTM stack, ~250x smaller."""

    def __init__(self, n_features: int, hidden_size: int):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden_size, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class Discriminator(nn.Module):
    """Conv1D stack over [value, recent history] -> ONE LOGIT per sample.

    Emitting a logit rather than a probability is defect #1's fix. Nothing here
    applies sigmoid; BCEWithLogitsLoss does it once and does it stably.
    """

    def __init__(self, seq_len: int, filters: list[int]):
        super().__init__()
        layers: list[nn.Module] = []
        in_ch = 1
        for out_ch in filters:
            layers += [
                nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.LeakyReLU(0.01),
            ]
            in_ch = out_ch
        self.conv = nn.Sequential(*layers)
        # Flatten before the head -- defect #4.
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch * seq_len, 32),
            nn.LeakyReLU(0.01),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, 1) -> conv wants (batch, channels, seq_len)
        return self.head(self.conv(x.transpose(1, 2))).squeeze(-1)


class GANModel(Model):
    """Conditional GAN for next-day return, with an MSE-anchored generator."""

    name = "gan"
    requires_scaling = True

    def __init__(
        self,
        generator_hidden: int = 64,
        discriminator_filters: list[int] | None = None,
        lambda_mse: float = 50.0,
        epochs: int = 60,
        batch_size: int = 64,
        g_learning_rate: float = 2e-4,
        d_learning_rate: float = 1e-4,
        early_stopping_patience: int = 10,
        random_state: int = 42,
    ) -> None:
        self.generator_hidden = generator_hidden
        self.discriminator_filters = discriminator_filters or [16, 32]
        self.lambda_mse = lambda_mse
        self.epochs = epochs
        self.batch_size = batch_size
        self.g_learning_rate = g_learning_rate
        self.d_learning_rate = d_learning_rate
        self.early_stopping_patience = early_stopping_patience
        self.random_state = random_state

        self.generator_: Generator | None = None
        self.y_scaler_ = TargetScaler()
        self.history_: list[dict[str, float]] = []
        self.best_epoch_: int = 0

    def _history_index(self, data: WindowedData) -> int:
        try:
            return data.feature_names.index(RETURN_FEATURE)
        except ValueError as exc:  # pragma: no cover - guarded by the feature set
            raise ValueError(f"GAN needs a {RETURN_FEATURE!r} feature in the panel") from exc

    def fit(self, train: WindowedData, val: WindowedData | None = None) -> GANModel:
        seed_everything(self.random_state)
        device = get_device()

        idx = self._history_index(train)
        self.y_scaler_.fit(train.y)

        # `yc` in the original: the recent history of the target series, which
        # conditions the discriminator. Standardised with the target's own
        # statistics so the real value and its history share a scale -- otherwise
        # the discriminator separates real from fake on scale alone.
        X = torch.tensor(train.X, dtype=torch.float32)
        y = torch.tensor(self.y_scaler_.transform(train.y), dtype=torch.float32)
        hist = torch.tensor(
            self.y_scaler_.transform(train.X[:, :, idx]), dtype=torch.float32
        ).unsqueeze(-1)

        loader = DataLoader(
            TensorDataset(X, y, hist), batch_size=self.batch_size, shuffle=True, drop_last=False
        )

        window = train.X.shape[1]
        self.generator_ = Generator(train.n_features, self.generator_hidden).to(device)
        discriminator = Discriminator(window + 1, self.discriminator_filters).to(device)

        # The discriminator learns slower than the generator by design: if it
        # wins outright the generator's adversarial gradient vanishes, which is
        # the failure mode the original hit for a different reason.
        g_opt = torch.optim.Adam(
            self.generator_.parameters(), lr=self.g_learning_rate, betas=(0.5, 0.999)
        )
        d_opt = torch.optim.Adam(
            discriminator.parameters(), lr=self.d_learning_rate, betas=(0.5, 0.999)
        )
        adversarial_loss = nn.BCEWithLogitsLoss()  # defect #1
        mse = nn.MSELoss()

        has_val = val is not None and len(val) > 0
        if has_val:
            Xv = torch.tensor(val.X, dtype=torch.float32).to(device)
            yv = torch.tensor(self.y_scaler_.transform(val.y), dtype=torch.float32).to(device)

        best_loss, best_state, since_improved = float("inf"), None, 0

        for epoch in range(self.epochs):
            self.generator_.train()
            discriminator.train()
            d_running, g_running, n_batches = 0.0, 0.0, 0

            for xb, yb, hb in loader:  # defect #3: real mini-batches
                xb, yb, hb = xb.to(device), yb.to(device), hb.to(device)
                fake = self.generator_(xb)

                real_seq = torch.cat([hb, yb.view(-1, 1, 1)], dim=1)
                fake_seq = torch.cat([hb, fake.detach().view(-1, 1, 1)], dim=1)

                # --- discriminator ---
                d_opt.zero_grad()
                d_real = discriminator(real_seq)
                d_fake = discriminator(fake_seq)
                d_loss = adversarial_loss(d_real, torch.ones_like(d_real)) + adversarial_loss(
                    d_fake, torch.zeros_like(d_fake)
                )
                d_loss.backward()
                d_opt.step()

                # --- generator ---
                g_opt.zero_grad()
                gen_seq = torch.cat([hb, fake.view(-1, 1, 1)], dim=1)
                d_on_fake = discriminator(gen_seq)
                # defect #2: adversarial term keeps it plausible, MSE keeps it correct
                g_loss = adversarial_loss(
                    d_on_fake, torch.ones_like(d_on_fake)
                ) + self.lambda_mse * mse(fake, yb)
                g_loss.backward()
                nn.utils.clip_grad_norm_(self.generator_.parameters(), max_norm=1.0)
                g_opt.step()

                # detach before converting: these are only for the loss history,
                # and keeping the graph alive per batch is pure overhead.
                d_running += d_loss.detach().item()
                g_running += g_loss.detach().item()
                n_batches += 1

            self.history_.append(
                {
                    "epoch": epoch,
                    "d_loss": d_running / max(n_batches, 1),
                    "g_loss": g_running / max(n_batches, 1),
                }
            )

            if not has_val:
                continue

            # Model selection on validation MSE, not on either adversarial loss.
            # GAN losses are a tug-of-war and say nothing about forecast quality.
            self.generator_.eval()
            with torch.no_grad():
                val_loss = float(mse(self.generator_(Xv), yv))
            if val_loss < best_loss - 1e-6:
                best_loss, since_improved = val_loss, 0
                best_state = copy.deepcopy(self.generator_.state_dict())
                self.best_epoch_ = epoch
            else:
                since_improved += 1
                if since_improved >= self.early_stopping_patience:
                    logger.debug("gan early stop at epoch %d (best %d)", epoch, self.best_epoch_)
                    break

        if best_state is not None:
            self.generator_.load_state_dict(best_state)
        return self

    def predict(self, data: WindowedData) -> np.ndarray:
        if self.generator_ is None:
            raise RuntimeError("fit() must be called before predict()")
        device = get_device()
        self.generator_.eval()
        with torch.no_grad():
            X = torch.tensor(data.X, dtype=torch.float32).to(device)
            scaled = self.generator_(X).cpu().numpy()
        return self.y_scaler_.inverse(scaled).astype(np.float64)

    def discriminator_collapsed(self, tolerance: float = 0.05) -> bool:
        """True if d_loss parked at 2*ln2 -- the original's failure signature.

        Kept as a first-class check because that number is what a broken GAN
        looks like from the outside, and the original's logs showed it for 500
        straight epochs without anyone noticing.
        """
        if not self.history_:
            return False
        tail = [h["d_loss"] for h in self.history_[-10:]]
        return bool(np.all(np.abs(np.array(tail) - 2 * np.log(2)) < tolerance))
