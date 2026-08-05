"""Stage 4: walk-forward training and evaluation, logged to MLflow."""

from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import TrainingParams, load_params, mlflow_settings, paths
from src.evaluation.metrics import evaluate_predictions
from src.features.windows import WindowedData, make_windows
from src.models.base import Model
from src.models.registry import model_factories
from src.training.splits import make_folds, split_by_dates

logger = logging.getLogger(__name__)


def scale_windows(
    train: WindowedData, val: WindowedData, test: WindowedData
) -> tuple[WindowedData, WindowedData, WindowedData]:
    """Standardise features using TRAIN-fold statistics only.

    Fitting a scaler on the full dataset and splitting afterwards is the classic
    time-series leak -- training features end up normalised using the range of
    the period being predicted -- so the scaler is refit inside every fold.

    Statistics are computed per feature across all samples and timesteps, so a
    feature's meaning does not drift by position within the window.
    """
    from sklearn.preprocessing import StandardScaler

    n, w, f = train.X.shape
    scaler = StandardScaler().fit(train.X.reshape(n * w, f))

    def apply(data: WindowedData) -> WindowedData:
        if len(data) == 0:
            return data
        shape = data.X.shape
        scaled = scaler.transform(data.X.reshape(-1, shape[2])).reshape(shape)
        return WindowedData(
            X=scaled.astype(np.float32),
            y=data.y,
            dates=data.dates,
            close=data.close,
            feature_names=data.feature_names,
        )

    return apply(train), apply(val), apply(test)


def run_fold(model: Model, train: WindowedData, val: WindowedData, test: WindowedData) -> np.ndarray:
    """Fit on train (early-stopping on val) and predict the test block."""
    if model.requires_scaling:
        train, val, test = scale_windows(train, val, test)
    model.fit(train, val)
    return model.predict(test)


def read_git_commit() -> str | None:
    """Current commit, for run provenance.

    $GIT_COMMIT wins because .git is excluded from the Docker build context.
    """
    from_env = os.environ.get("GIT_COMMIT", "").strip()
    if from_env:
        return from_env
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def run_benchmark(
    training: TrainingParams | None = None,
    horizon: int | None = None,
    window_size: int | None = None,
) -> pd.DataFrame:
    """Train every configured model across every walk-forward fold.

    Arguments default to None and resolve from params.yaml -- literal defaults
    would mean `python -m src.training` silently ignored the file.
    """
    import mlflow

    all_params = load_params()
    training = training or all_params["training"]
    horizon = horizon if horizon is not None else all_params["features"].horizon
    window_size = window_size if window_size is not None else all_params["features"].window_size

    paths.ensure_dirs()
    panel = pd.read_parquet(paths.feature_panel)
    data = make_windows(panel, window_size)

    mlflow.set_tracking_uri(mlflow_settings.resolved_tracking_uri())
    mlflow.set_experiment(mlflow_settings.experiment_name)
    commit = read_git_commit()

    folds = make_folds(
        dates=data.dates,
        n_folds=training.n_folds,
        test_days=training.test_days,
        min_train_days=training.min_train_days,
        horizon=horizon,
    )

    rows: list[dict] = []

    for model_name, factory in model_factories(training.models, training.random_state):
        with mlflow.start_run(run_name=model_name):
            mlflow.log_params(
                {
                    "model": model_name,
                    "n_features": data.n_features,
                    "window_size": window_size,
                    "horizon": horizon,
                    "n_folds": len(folds),
                    "test_days": training.test_days,
                    "random_state": training.random_state,
                    **{f"{model_name}_{k}": v
                       for k, v in (training.models.get(model_name, {}) or {}).items()},
                }
            )
            if commit:
                mlflow.set_tag("git_commit", commit)

            fold_metrics: list[dict[str, float]] = []
            for fold in folds:
                train, val, test = split_by_dates(data, fold)
                if len(train) == 0 or len(test) == 0:
                    continue

                # Fresh model per fold -- see model_factories() for why.
                preds = run_fold(factory(), train, val, test)
                metrics = evaluate_predictions(test.y, preds, test.close)
                metrics["fold"] = float(fold.index)
                fold_metrics.append(metrics)

                for key, value in metrics.items():
                    if np.isfinite(value):
                        mlflow.log_metric(f"fold_{key}", value, step=fold.index)

                rows.append({"model": model_name, **metrics})

            if not fold_metrics:
                logger.warning("no usable folds for %s", model_name)
                continue

            summary = pd.DataFrame(fold_metrics).drop(columns=["fold"])
            for key in summary.columns:
                mean, std = summary[key].mean(), summary[key].std()
                if np.isfinite(mean):
                    mlflow.log_metric(f"mean_{key}", float(mean))
                if np.isfinite(std):
                    mlflow.log_metric(f"std_{key}", float(std))

            logger.info(
                "%-8s price_rmse=%.3f (+/-%.3f)  dir_acc=%.3f  rmse_return=%.5f",
                model_name,
                summary["price_rmse"].mean(),
                summary["price_rmse"].std(),
                summary["directional_accuracy"].mean(),
                summary["rmse_return"].mean(),
            )

    results = pd.DataFrame(rows)
    _write_reports(results)
    return results


def _write_reports(results: pd.DataFrame) -> None:
    """Persist the per-fold table, the summary, and metrics.json for DVC."""
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(paths.results_table, index=False)

    numeric = results.select_dtypes(include=[np.number]).columns.drop("fold", errors="ignore")
    agg = results.groupby("model")[list(numeric)].agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join(c).rstrip("_") for c in agg.columns.to_flat_index()]
    agg = agg.sort_values("price_rmse_mean")
    agg.to_csv(paths.reports_dir / "summary.csv", index=False)

    headline = {
        row["model"]: {
            "price_rmse": float(row["price_rmse_mean"]),
            "price_rmse_std": float(row["price_rmse_std"]),
            "directional_accuracy": float(row["directional_accuracy_mean"]),
            "rmse_return": float(row["rmse_return_mean"]),
        }
        for _, row in agg.iterrows()
    }
    Path(paths.metrics_file).write_text(json.dumps(headline, indent=2), encoding="utf-8")
    logger.info("wrote %s and %s", paths.results_table, paths.metrics_file)
