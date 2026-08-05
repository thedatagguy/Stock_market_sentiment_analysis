# Stock Prediction with Sentiment Analysis

Forecasting AMZN's next-day move from Twitter sentiment and technical indicators
using a conditional GAN, built as a reproducible pipeline with DVC, MLflow, and
Docker.

## Results

Five walk-forward folds over Sep 2021 – Sep 2022 (AMZN):

| Model | Price RMSE | Directional accuracy |
|---|---|---|
| GAN | **$3.60** ± 0.63 | 47% |
| GRU | $3.68 ± 0.56 | 49% |

Per-fold RMSE ranges $2.82 to $4.43. That spread is why every number here comes
from five rolling folds rather than one holdout — on a single fold this project
could have reported almost anything.

Directional accuracy sits near 50%, which is the honest read: the models track
the price level but show no reliable edge on *which way* it moves next. With one
year of data and a median of 8 tweets per day, that is roughly what you would
expect.

## Design decisions

**Predict returns, not price levels.** The target is `log(close[t+1]/close[t])`.
If you predict the next *close* from a window that already contains today's
close, "copy the last value" is nearly optimal — so RMSE on price levels largely
measures how well the network learned to copy. In return space that strategy
scores exactly zero. Dollar RMSE is still reported, reconstructed as
`close × exp(prediction)`, because it is the interpretable number.

**Walk-forward validation with an embargo.** Five rolling-origin folds, split
chronologically. Training windows expand, which is how retraining actually works
in production. The last day of each training window is dropped because its target
lands on the first test day.

**Scaling fit per fold.** `StandardScaler` is fit on the training fold only, then
applied to validation and test. Fitting on the full dataset before splitting
would let the test period's range inform training.

**Tweets attributed to the session they precede.** A feature row for day *t*
holds everything knowable by that day's close, so its sentiment comes from tweets
posted in `(close of t-1, close of t]`. Tweets after the 16:00 ET close roll to
the next session and weekend tweets roll to Monday — otherwise a plain date join
silently discards ~18% of the corpus and attaches after-hours news to a session
that had already closed.

**Scale-free features.** Nothing is a price level. Moving averages become ratios
to the current close, MACD is divided by close, Bollinger becomes %B, volume
becomes a log ratio to its own average. Raw levels would mostly encode *when in
the year* a sample is from.

**Model sized to the data.** 217 training windows supports a ~35K-parameter
generator, not a multi-million-parameter one. Training early-stops on a
validation split carved from the training fold.

## The model

A conditional GAN for next-day return:

- **Generator** — a GRU over the 10-day feature window, emitting one scalar.
- **Discriminator** — a 1-D CNN that sees the predicted value *concatenated with
  the recent history of returns* and judges whether that continuation is real.
  It emits a logit; `BCEWithLogitsLoss` applies the sigmoid once, internally.
- **Generator loss** — `adversarial + λ·MSE`. The adversarial term alone only
  asks "is this plausible?", never "is this correct?", so a generator producing
  realistic-looking noise would win. The reconstruction term anchors it.

A plain GRU — the same generator without the adversarial part — is trained
alongside as the comparison, so the difference between them is what the
adversarial training is worth.

## Pipeline

```
data/raw/*.csv
   │  src.ingestion    schema validation, filter to ticker
   ▼
data/interim/{tweets,prices}.parquet
   │  src.sentiment    VADER scoring, session attribution, daily aggregation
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

**19 features per day:** 15 technical (returns, MA ratios, momentum, MACD,
Bollinger %B, RSI, volatility, volume ratio, intraday range) and 4 sentiment
(mean, dispersion, log tweet count, day-over-day change).

## Data

Two CSVs in `data/raw/`, tracked by DVC (pointers are in git, the files are not):

| File | Contents |
|---|---|
| `stock_tweets.csv` | `Date, Tweet, Stock Name, Company Name` — 80,793 tweets across 25 tickers, 4,089 of them AMZN |
| `stock_yfinance_data.csv` | `Date, Open, High, Low, Close, Adj Close, Volume, Stock Name` — daily OHLCV, 252 sessions per ticker |

Both are a Kaggle export covering 2021-09-30 to 2022-09-29. There is no DVC
remote configured, so a fresh clone gets the pointers but not the data — download
the CSVs into `data/raw/` before running. To make the data recoverable from your
own machine:

```bash
uv run dvc remote add -d localstore /path/to/store && uv run dvc push
```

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

Tests — 28 cases, mostly leakage guards:

```bash
uv run pytest
```

## Experiment tracking

Runs log to `sqlite:///mlflow.db` by default, so no server is needed:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Each run records the hyperparameters, per-fold metrics (as steps, so you get a
chart across folds), the mean and std across folds, and the git commit.

## Docker

```bash
docker compose up -d mlflow
docker compose run --rm pipeline python -m src.training
```

MLflow UI at http://localhost:5000. The pipeline container writes to the same
`data/` and `reports/` directories as a host-side run.

## Layout

```
src/
  config/       env settings + typed params.yaml views
  ingestion/    raw CSV → validated parquet
  sentiment/    VADER scoring, session attribution, daily aggregation
  features/     technical indicators, panel assembly, windowing
  models/       GRU and GAN behind one fit/predict interface
  training/     walk-forward splits, fold runner, MLflow logging
  evaluation/   metrics
tests/          leakage guards, indicator correctness, sentiment aggregation
notebooks/      exploratory prototype
```

## Limitations

- One year of data, 252 trading days, 217 supervised windows. Small.
- The tweet stream is thin — a median of 8 AMZN tweets per day — so the daily
  sentiment features are noisy by construction, and this project does not
  demonstrate that sentiment adds predictive value.
- VADER is a general social-media lexicon and does not understand finance slang
  ("calls", "puts", "bullish"). A finance-domain model like FinBERT is the
  obvious upgrade.
- Single ticker. The source files cover 25, which would give ~25× the training
  data and is the most valuable next step.
- No transaction costs, slippage, or position sizing. This is a modelling study,
  not a trading system.
