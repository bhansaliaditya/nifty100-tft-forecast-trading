"""Score PatchTST and TFT predictions with the shared backtest.

PatchTST and TFT are the neuralforecast models in `kaggle_train`. This module
does not fit them. `run_sequence` collects their predictions and scores them.
Importing this module does not train anything.
"""

from typing import Any

import pandas as pd
import torch

# After LightGBM has started its own OpenMP pool, a multi-threaded transformer
# backward deadlocks. One PyTorch thread keeps the two libraries in one process.
torch.set_num_threads(1)

from trading.config import resolve_path
from trading.eval.backtest import run_backtest
from trading.eval.metrics import compute_metrics
from trading.eval.splits import walk_forward_splits
from trading.models.baseline import _metric_row, fold_frames

PREDICTION_COLUMNS = ["symbol", "timestamp", "prediction"]
_LIBRARY_NAMES = ("patchtst", "tft")


def _device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("sequence.device is cuda, but CUDA is not available")
        return torch.device("cuda")
    raise ValueError("sequence.device must be cpu or cuda")


def run_sequence(
    bars: pd.DataFrame,
    config: dict[str, Any],
    name: str,
    dataset: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collect PatchTST or TFT predictions and score them with the shared backtest.

    Predictions land in `{name}_predictions.parquet` and metrics in
    `{name}_baseline.csv`, with the same columns as the LightGBM report.
    """
    if name not in _LIBRARY_NAMES:
        raise ValueError(f"{name} is not a neuralforecast model")
    if dataset is None:
        from trading.models.baseline import assemble_dataset
        dataset = assemble_dataset(bars, config)
    from trading.models.kaggle_train import collect_library_predictions

    folds = walk_forward_splits(bars, config)
    written = collect_library_predictions(dataset, list(folds.folds), config, (name,))
    predictions = written[name]
    reports = resolve_path(config, "reports_dir")
    reports.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(reports / f"{name}_predictions.parquet", index=False)
    metrics = score_predictions(predictions, bars, dataset, config, name=name)
    return predictions, metrics


def score_predictions(
    predictions: pd.DataFrame,
    bars: pd.DataFrame,
    dataset: pd.DataFrame,
    config: dict[str, Any],
    name: str | None = None,
    model: str | None = None,
) -> pd.DataFrame:
    """Score a prediction file with the same backtest and metrics as LightGBM.

    Predictions at or after the lockbox are refused. When `name` is set, the
    metrics are written to `{name}_baseline.csv`.
    """
    required = ["symbol", "timestamp", "prediction", "horizon", "fold"]
    missing = [column for column in required if column not in predictions.columns]
    if missing:
        raise ValueError(f"Predictions are missing columns: {missing}")
    folds = walk_forward_splits(bars, config)
    _guard_lockbox(predictions, folds.lockbox_start)
    predictions = _traded_horizons(predictions, config)
    predictions = _decision_times(predictions, config)
    by_fold = {fold.fold: fold for fold in folds.folds}
    rows = []
    grouped = predictions.groupby(["fold", "horizon"], sort=False)
    for (fold_id, horizon), group in grouped:
        fold = by_fold[int(fold_id)]
        if group["timestamp"].min() < fold.test_start or group["timestamp"].max() >= fold.test_end:
            raise ValueError(f"{horizon} fold {fold_id} leaves its test month")
        _, test = fold_frames(dataset, fold, config, str(horizon))
        actuals = test[["symbol", "timestamp", f"target_{horizon}"]].rename(
            columns={f"target_{horizon}": "actual"}
        )
        prices = bars[bars["symbol"].isin(fold.symbols)]
        trades = run_backtest(group, prices, str(horizon), config, model=model if model is not None else name)
        rows.append(_metric_row(fold, str(horizon), compute_metrics(group, actuals, trades, config)))
    if not rows:
        raise ValueError("No predictions to score")
    metrics = pd.DataFrame(rows)
    if name is not None:
        reports = resolve_path(config, "reports_dir")
        reports.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(reports / f"{name}_baseline.csv", index=False)
    return metrics


def _guard_lockbox(frame: pd.DataFrame, lockbox_start: pd.Timestamp) -> None:
    if frame.empty:
        return
    latest = pd.Timestamp(frame["timestamp"].max())
    start = pd.Timestamp(lockbox_start)
    if latest.tzinfo is None and start.tzinfo is not None:
        latest = latest.tz_localize(start.tzinfo)
    elif latest.tzinfo is not None and start.tzinfo is not None:
        latest = latest.tz_convert(start.tzinfo)
    if latest >= start:
        raise ValueError("sequence data reaches the lockbox")


def _traded_horizons(predictions: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Keep the horizons the config still trades. Older files may also hold next_3h."""
    known = set(config["targets"]["horizons"])
    kept = predictions.loc[predictions["horizon"].isin(known)].copy()
    if kept.empty:
        unknown = sorted(set(predictions["horizon"]) - known)
        raise ValueError(f"Predictions use horizons that are not traded: {unknown}")
    return kept


def _decision_times(predictions: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Keep the clocks the config still trades. Older files may also hold 10:15."""
    clocks = pd.to_datetime(predictions["timestamp"]).dt.strftime("%H:%M")
    kept = predictions.loc[clocks.isin(config["market"]["decision_times"])].copy()
    if kept.empty:
        raise ValueError("Predictions have no rows at the traded decision times")
    return kept
