"""Environment-driven configuration.

Split deliberately from `params.py`: this file holds things that change with
*where* the code runs (tracking server URL, cache locations), while params.yaml
holds things that change the *result* (window sizes, hyperparameters). Only the
latter belongs in a DVC stage's dependency list.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class PathConfig(BaseSettings):
    """Filesystem layout. Overridable via STOCK_* env vars for containers."""

    model_config = SettingsConfigDict(env_prefix="STOCK_", env_file=".env", extra="ignore")

    raw_dir: Path = Path("data/raw")
    interim_dir: Path = Path("data/interim")
    processed_dir: Path = Path("data/processed")
    reports_dir: Path = Path("reports")

    tweets_file: str = "stock_tweets.csv"
    prices_file: str = "stock_yfinance_data.csv"

    @property
    def raw_tweets(self) -> Path:
        return self.raw_dir / self.tweets_file

    @property
    def raw_prices(self) -> Path:
        return self.raw_dir / self.prices_file

    @property
    def tweets_parquet(self) -> Path:
        return self.interim_dir / "tweets.parquet"

    @property
    def prices_parquet(self) -> Path:
        return self.interim_dir / "prices.parquet"

    @property
    def daily_sentiment(self) -> Path:
        return self.interim_dir / "daily_sentiment.parquet"

    @property
    def feature_panel(self) -> Path:
        return self.processed_dir / "feature_panel.parquet"

    @property
    def metrics_file(self) -> Path:
        return self.reports_dir / "metrics.json"

    @property
    def results_table(self) -> Path:
        return self.reports_dir / "benchmark.csv"

    def ensure_dirs(self) -> None:
        for d in (self.raw_dir, self.interim_dir, self.processed_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)


class MLflowConfig(BaseSettings):
    """MLflow tracking.

    The env_prefix means `tracking_uri` reads MLFLOW_TRACKING_URI -- the same
    variable MLflow's own client honours -- so compose and this config cannot
    drift apart.
    """

    model_config = SettingsConfigDict(env_prefix="MLFLOW_", env_file=".env", extra="ignore")

    tracking_uri: str = ""
    experiment_name: str = "stock-sentiment"

    #: Local fallback when no server is configured. Deliberately SQLite and not
    #: the classic ./mlruns directory: current MLflow puts the filesystem store
    #: in maintenance mode and raises rather than using it. SQLite needs no
    #: server, so `dvc repro` still works on a bare checkout.
    local_backend: str = "sqlite:///mlflow.db"

    def resolved_tracking_uri(self) -> str:
        return self.tracking_uri or self.local_backend


paths = PathConfig()
mlflow_settings = MLflowConfig()
