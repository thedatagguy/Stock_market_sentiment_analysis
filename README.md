# Stock Prediction with Sentiment Analysis

Predicting AMZN's next-day move from Twitter sentiment and technical indicators,
using a GAN. This is a rebuild of a college notebook into a modular, reproducible
pipeline with DVC, MLflow, and Docker.

## Results

Five walk-forward folds, AMZN, Sep 2021 – Sep 2022:

| Model | Price RMSE | Directional accuracy |
|---|---|---|
| GAN | **$3.60** ± 0.63 | 47.0% |
| GRU | $3.68 ± 0.56 | 49.0% |

The original notebook reported $3.87 from a single 20-day holdout. These numbers
come from five rolling folds instead, which is a harder test — the spread column
is there because one fold of a noisy daily series is mostly luck.

Directional accuracy sitting near 50% is the honest read: the models track the
price level well but have little edge on *which way* it moves next.

## What changed from the notebook

**Predicts returns, not price levels.** The target is `log(close[t+1]/close[t])`.
Predicting the next *close* from a window that already contains today's close
means "copy the last value" is nearly optimal, so RMSE on levels mostly measures
how well the network learned to copy.

**Fixed four bugs in the GAN** (`src/models/gan.py`):

| Bug | Effect |
|---|---|
| `Dense(1, activation='sigmoid')` fed to `BCE(from_logits=True)` | Sigmoid applied twice. `d_loss` sat at 1.386 = 2·ln2 for all 500 epochs — the discriminator never learned, so the GAN never really trained |
| Generator loss purely adversarial | Nothing asked the forecast to be *correct*, only *plausible*. Added `λ·MSE` |
| One full-batch gradient step per epoch | "500 epochs" meant 500 updates. Now properly mini-batched |
| No `Flatten()` in the discriminator | Dense applied to a 3-D conv output, giving per-timestep scores instead of one per sample |

Generator went from ~8.4M parameters to ~35k, on ~200 training windows.

**Fixed the scaler leak.** `normalize_data` fit a `MinMaxScaler` on train *and*
test before splitting, so training features were scaled using the range of the
period being predicted. Now fit per fold on training data only.

**Fixed two indicators.** MACD was `EMA26(Close) − EMA12(Open)` — two different
series, fast/slow swapped. `logmomentum = log(Close − 1)` was a monotone
transform of the target, not momentum.

**Recovered 18% of the tweets.** The original truncated tweet timestamps to dates
and left-joined onto trading days, silently dropping every weekend and holiday
tweet and attaching after-hours tweets to a session that had already closed. Now
each tweet is attributed to the session whose close it precedes.

**Walk-forward validation with an embargo.** Five rolling folds instead of one
20-day holdout. The last day of each training window is dropped, because its
target lands on the first test day.

## Pipeline

```
data/raw/*.csv
   │  src.ingestion    schema validation, filter to ticker
   ▼
data/interim/{tweets,prices}.parquet
   │  src.sentiment    VADER scoring, trading-day attribution, daily aggregation
   ▼
data/interim/daily_sentiment.parquet
   │  src.features     technical indicators, sentiment join, rolling windows
   ▼
data/processed/feature_panel.parquet
   │  src.training     walk-forward CV → MLflow
   ▼
reports/{benchmark,summary}.csv + metrics.json
```

Each stage is a DVC stage wired to specific `params.yaml` keys, so changing
`features.window_size` re-runs features and training, while changing
`training.models.gan.epochs` re-runs only training.

## Setup

```bash
uv sync --extra dev
```

Reproduce everything (~25 seconds):

```bash
uv run dvc repro
```

Or run stages individually:

```bash
uv run python -m src.ingestion
uv run python -m src.sentiment
uv run python -m src.features
uv run python -m src.training
```

Tests:

```bash
uv run pytest
```

## Docker

```bash
docker compose up -d mlflow
docker compose run --rm pipeline python -m src.training
```

MLflow UI at http://localhost:5000. Without the compose stack, runs log to a
local `sqlite:///mlflow.db`, so `dvc repro` works with no server:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Layout

```
src/
  config/       env settings + typed params.yaml views
  ingestion/    raw CSV → validated parquet
  sentiment/    VADER scoring, trading-day attribution, daily aggregation
  features/     technical indicators, panel assembly, windowing
  models/       GRU and GAN behind one fit/predict interface
  training/     walk-forward splits, fold runner, MLflow logging
  evaluation/   metrics
tests/          leakage guards, indicator correctness, sentiment aggregation
notebooks/      the original notebook, archived unchanged
```

## Notes

- `params.yaml` is the single source of truth for anything that changes a result.
- Data is a static Kaggle export (2021-09-30 → 2022-09-29). One year, 252 trading
  days, 4,089 AMZN tweets — a small sample, and results should be read that way.
- The tweet stream is thin: a median of 8 tweets/day. Sentiment features built on
  that are noisy by construction.
