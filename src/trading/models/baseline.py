"""Walk-forward driver for the LightGBM baseline.

One model is fit per horizon per fold, on the purged training rows only, then
scored on that fold's test month. Calling `run_baseline` is the training run.
Importing this module does not train anything.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from trading.config import load_config, resolve_path
from trading.eval.backtest import run_backtest
from trading.eval.metrics import Metrics, compute_metrics
from trading.eval.splits import Split, training_row_mask, walk_forward_splits
from trading.features.features import feature_columns, make_features
from trading.logging_setup import setup_logging
from trading.features.targets import make_targets
from trading.models.base import Model
from trading.models.lgbm import LightGBMModel

logger = logging.getLogger("trading.models.baseline")

ModelFactory = Callable[[str, Split], Model]


@dataclass(frozen=True)
class BaselineReport:
    predictions: pd.DataFrame
    metrics: pd.DataFrame


def assemble_dataset(
    bars: pd.DataFrame,
    config: dict[str, Any],
    industry: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Features and targets for every stock bar, joined on symbol and time.

    Nifty and VIX stay context columns. They are not rows in the result. When
    `industry` is omitted and `data/universe.csv` is present, industry groups
    are read from that file.
    """
    logger.info("building features and targets")
    if bars.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("bars has duplicate symbol and timestamp")
    nifty = config["features"]["nifty_symbol"]
    vix = config["features"]["vix_symbol"]
    context = {nifty, vix}
    missing = context - set(bars["symbol"])
    if missing:
        raise ValueError(f"Bars are missing market context: {sorted(missing)}")

    stocks = bars[~bars["symbol"].isin(context)].copy()
    if stocks.empty:
        raise ValueError("Bars have no stocks to model")
    market = bars[bars["symbol"].isin(context)]
    if industry is None:
        industry = _industry_from_universe(config)

    features = make_features(stocks, market, config, industry)
    targets = make_targets(stocks, config["targets"]["horizons"], config)
    dataset = features.merge(targets, on=["symbol", "timestamp"], how="left")
    logger.info("dataset has %d rows", len(dataset))
    return dataset


def fold_frames(
    dataset: pd.DataFrame,
    fold: Split,
    config: dict[str, Any],
    horizon: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Purged training rows and the test-month rows for one fold and horizon.

    Training rows are decision times for symbols in the fold, inside the
    training window, with a real target. A row whose label reaches the test
    month is left out. Test rows are the fold's decision times in the test
    month, including ones whose target is empty.
    """
    target = f"target_{horizon}"
    _require(dataset, ["symbol", "timestamp", "is_decision", "eligible", target])
    stamps = dataset["timestamp"]
    universe = dataset["symbol"].isin(fold.symbols)
    decisions = dataset["is_decision"].astype(bool) & dataset["eligible"].astype(bool) & universe
    trainable = training_row_mask(stamps, fold, config) & decisions & dataset[target].notna()
    test = decisions & (stamps >= fold.test_start) & (stamps < fold.test_end)
    return dataset.loc[trainable].copy(), dataset.loc[test].copy()


def run_baseline(
    bars: pd.DataFrame,
    config: dict[str, Any],
    dataset: pd.DataFrame | None = None,
    industry: dict[str, str] | None = None,
    model_factory: ModelFactory | None = None,
) -> BaselineReport:
    """Fit one model per horizon per fold and score each test month.

    This is the training run. Predictions and metrics are written under the
    reports directory, and each fitted model is written under the models directory.
    """
    if dataset is None:
        dataset = assemble_dataset(bars, config, industry)
    _require(dataset, ["symbol", "timestamp", "is_decision", "eligible", *feature_columns(config)])

    factory = model_factory or (lambda horizon, fold: LightGBMModel(horizon, config))
    folds = walk_forward_splits(bars, config)
    horizons = list(config["targets"]["horizons"])
    prediction_frames = []
    metric_rows = []

    for fold in folds.folds:
        if not fold.symbols:
            continue
        for horizon in horizons:
            train, test = fold_frames(dataset, fold, config, horizon)
            if train.empty or test.empty:
                logger.info("fold %s %s: nothing to fit", fold.fold, horizon)
                continue
            logger.info("fold %s %s: %d train rows, %d test rows", fold.fold, horizon, len(train), len(test))
            model = factory(horizon, fold)
            model.fit(train)
            model.save(_model_path(config, model.name, horizon, fold.fold))
            predicted = model.predict(test)
            predicted["horizon"] = horizon
            predicted["fold"] = fold.fold
            prediction_frames.append(predicted)

            actuals = test[["symbol", "timestamp", f"target_{horizon}"]].rename(
                columns={f"target_{horizon}": "actual"}
            )
            price_bars = bars[bars["symbol"].isin(fold.symbols)]
            trades = run_backtest(predicted, price_bars, horizon, config, model=model.name)
            metric_rows.append(_metric_row(fold, horizon, compute_metrics(predicted, actuals, trades, config)))

    if not prediction_frames:
        raise ValueError("Walk-forward produced no predictions")

    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions = predictions.sort_values(["horizon", "fold", "timestamp", "symbol"]).reset_index(drop=True)
    metrics = pd.DataFrame(metric_rows)
    _write_report(predictions, metrics, config)
    return BaselineReport(predictions=predictions, metrics=metrics)


def _metric_row(fold: Split, horizon: str, metrics: Metrics) -> dict[str, Any]:
    return {
        "fold": fold.fold,
        "horizon": horizon,
        "test_start": fold.test_start,
        "test_end": fold.test_end,
        "ic": metrics.ic,
        "rank_ic": metrics.rank_ic,
        "hit_rate": metrics.hit_rate,
        "sharpe": metrics.sharpe,
        "max_drawdown": metrics.max_drawdown,
        "turnover": metrics.turnover,
        "pnl": metrics.pnl,
        "costs": metrics.costs,
        "gross_pnl": metrics.gross_pnl,
        "n_trades": metrics.n_trades,
        "n_days": metrics.n_days,
    }


def _model_path(config: dict[str, Any], name: str, horizon: str, fold: int) -> Path:
    return resolve_path(config, "models_dir") / name / horizon / f"fold_{fold:03d}.txt"


def _write_report(predictions: pd.DataFrame, metrics: pd.DataFrame, config: dict[str, Any]) -> None:
    reports = resolve_path(config, "reports_dir")
    reports.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(reports / "lightgbm_predictions.parquet", index=False)
    metrics.to_csv(reports / "lightgbm_baseline.csv", index=False)


def _industry_from_universe(config: dict[str, Any]) -> dict[str, str] | None:
    path = resolve_path(config, "data_dir") / "universe.csv"
    if not path.is_file():
        return None
    universe = pd.read_csv(path)
    return dict(zip(universe["symbol"], universe["industry"]))


def _require(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")


def _load_bars(config: dict[str, Any]) -> pd.DataFrame:
    frames = []
    for path in sorted(resolve_path(config, "bars_dir").glob("*.parquet")):
        frame = pd.read_parquet(path)
        frame["symbol"] = path.stem
        frames.append(frame)
    if not frames:
        raise ValueError("No bar files in the bars directory")
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    cfg = load_config()
    setup_logging(cfg["logging"]["level"], resolve_path(cfg, "logs_dir") / "baseline.log")
    bars = _load_bars(cfg)
    logger.info("loaded %d bars for %d symbols", len(bars), bars["symbol"].nunique())
    report = run_baseline(bars, cfg)
    totals = report.metrics.groupby("horizon")[["ic", "rank_ic", "hit_rate", "sharpe", "pnl"]].mean()
    logger.info("mean metric by horizon\n%s", totals.to_string())
    logger.info("total pnl by horizon\n%s", report.metrics.groupby("horizon")["pnl"].sum().to_string())
