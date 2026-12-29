"""Phase 8 comparison: walk-forward leaderboard, noise check, and champion v1.

The walk-forward months pick the champion. The lockbox is scored after that
choice, and is not used to rank the models. A monthly lockbox forecast is
scored the same way as the walk-forward sequence models. LightGBM is scored
with the same cost hurdle as PatchTST and TFT. Importing this module does not
train anything and does not open the lockbox.
"""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass
from math import erf, sqrt
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from trading.config import load_config, resolve_path
from trading.eval.backtest import run_backtest
from trading.eval.metrics import compute_metrics
from trading.eval.splits import Split, walk_forward_splits
from trading.logging_setup import setup_logging

logger = logging.getLogger("trading.eval.leaderboard")


def _model_helpers():
    """Imported late so `trading.models` can still load `trading.eval.backtest`."""
    from trading.models.baseline import _load_bars, _metric_row, assemble_dataset, fold_frames
    from trading.models.lgbm import LightGBMModel
    from trading.models.sequence import score_predictions

    return _load_bars, _metric_row, assemble_dataset, fold_frames, LightGBMModel, score_predictions

WINDOW_COLUMNS = [
    "model",
    "fold",
    "horizon",
    "test_start",
    "test_end",
    "ic",
    "rank_ic",
    "hit_rate",
    "sharpe",
    "max_drawdown",
    "turnover",
    "pnl",
    "costs",
    "gross_pnl",
    "n_trades",
    "n_days",
]
SUMMARY_COLUMNS = [
    "model",
    "horizon",
    "n_windows",
    "ic",
    "rank_ic",
    "hit_rate",
    "sharpe",
    "max_drawdown",
    "turnover",
    "pnl",
    "costs",
    "gross_pnl",
    "n_trades",
    "n_days",
]
NOISE_COLUMNS = [
    "model_a",
    "model_b",
    "horizon",
    "n_windows",
    "mean_pnl_diff",
    "t_stat",
    "p_value",
    "distinguishable",
]
LOCKBOX_FOLD = -1
NOISE_ALPHA = 0.05


@dataclass(frozen=True)
class Leaderboard:
    windows: pd.DataFrame
    summary: pd.DataFrame
    noise: pd.DataFrame
    champion: str
    common_pnl: dict[str, float]


def build_leaderboard(
    config: dict[str, Any],
    bars: pd.DataFrame | None = None,
    dataset: pd.DataFrame | None = None,
    predictions: dict[str, pd.DataFrame] | None = None,
) -> Leaderboard:
    """Score every model on the walk-forward months and write the leaderboard.

    Predictions that reach the lockbox are refused. The lockbox is not scored
    here. When `predictions` is omitted, `{model}_predictions.parquet` is read
    from the reports directory.
    """
    _load_bars, _, assemble_dataset, _, _, score_predictions = _model_helpers()
    if bars is None:
        bars = _load_bars(config)
    if dataset is None:
        dataset = assemble_dataset(bars, config)
    names = list(config["models"])
    if predictions is None:
        predictions = {name: _load_predictions(config, name) for name in names}
    missing = [name for name in names if name not in predictions]
    if missing:
        raise ValueError(f"Leaderboard is missing predictions for: {missing}")

    folds = walk_forward_splits(bars, config)
    window_frames = []
    for name in names:
        scored = score_predictions(predictions[name], bars, dataset, config, model=name)
        scored.insert(0, "model", name)
        window_frames.append(scored.loc[:, WINDOW_COLUMNS])
    windows = pd.concat(window_frames, ignore_index=True)
    _refuse_lockbox_windows(windows, folds.lockbox_start)

    summary = _summarize(windows)
    common = _common_windows(windows, names, list(config["targets"]["horizons"]))
    noise = _noise_check(common)
    common_pnl = {
        name: float(common.loc[common["model"] == name, "pnl"].sum())
        for name in names
    }
    champion = _pick_champion(common_pnl, summary)
    board = Leaderboard(
        windows=windows,
        summary=summary,
        noise=noise,
        champion=champion,
        common_pnl=common_pnl,
    )
    _write_leaderboard(board, config)
    logger.info("champion from walk-forward months: %s", champion)
    logger.info("common-window pnl: %s", common_pnl)
    return board


def lockbox_split(bars: pd.DataFrame, config: dict[str, Any]) -> Split:
    """One fold whose test window is the lockbox. Training uses the same purge and embargo."""
    folds = walk_forward_splits(bars, config)
    tz = ZoneInfo(config["project"]["timezone"])
    days = _calendar_days(bars, config, tz)
    lockbox_days = days[(days >= folds.lockbox_start) & (days < folds.lockbox_end)]
    if len(lockbox_days) == 0:
        raise ValueError("No trading days in the lockbox")

    test_start = lockbox_days[0]
    test_pos = int(days.get_indexer([test_start])[0])
    embargo = int(config["evaluation"]["embargo_trading_days"])
    train_pos = test_pos - embargo - 1
    if train_pos < 0:
        raise ValueError("Not enough history before the lockbox")
    train_end_day = days[train_pos]
    window_start = train_end_day - pd.DateOffset(months=int(config["evaluation"]["train_months"]))
    later = days[days >= window_start.normalize()]
    if len(later) == 0:
        raise ValueError("Lockbox training window is empty")
    train_start_day = later[0]
    history = pd.DateOffset(months=int(config["eligibility"]["min_history_months"]))
    first_bar = bars.groupby("symbol")["timestamp"].min()
    context = {config["features"]["nifty_symbol"], config["features"]["vix_symbol"]}
    test_month = test_start.replace(day=1)
    symbols = tuple(
        sorted(
            symbol
            for symbol, started in first_bar.items()
            if symbol not in context and pd.Timestamp(started) <= test_month - history
        )
    )
    return Split(
        fold=LOCKBOX_FOLD,
        train_start=train_start_day,
        train_end=(train_end_day + pd.Timedelta(days=1)).normalize(),
        test_start=test_start,
        test_end=folds.lockbox_end,
        symbols=symbols,
    )


def lockbox_month_splits(bars: pd.DataFrame, config: dict[str, Any]) -> list[Split]:
    """Monthly walk-forward folds whose test months sit inside the lockbox.

    Each fold uses the same 12-month train window, embargo, and purge as the
    walk-forward sequence models. The lockbox stays closed while those months
    pick the champion.
    """
    walk = walk_forward_splits(bars, config)
    opened = copy.deepcopy(config)
    opened["evaluation"]["lockbox_months"] = 0
    full = walk_forward_splits(bars, opened)
    months = [
        fold
        for fold in full.folds
        if fold.test_start >= walk.lockbox_start and fold.test_start < walk.lockbox_end
    ]
    if not months:
        raise ValueError("No monthly walk-forward folds fall inside the lockbox")
    return months


def run_champion_lockbox(
    config: dict[str, Any],
    champion: str,
    bars: pd.DataFrame | None = None,
    dataset: pd.DataFrame | None = None,
    forecaster: Any | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit `champion` on the pre-lockbox window and score the lockbox once."""
    if champion not in config["models"]:
        raise ValueError(f"Unknown champion {champion!r}")
    _load_bars, _, assemble_dataset, _, _, _ = _model_helpers()
    if bars is None:
        bars = _load_bars(config)
    if dataset is None:
        dataset = assemble_dataset(bars, config)

    fold = lockbox_split(bars, config)
    if champion == "lightgbm":
        predictions = _lightgbm_lockbox(dataset, fold, config)
    else:
        predictions = _library_lockbox(dataset, fold, config, champion, forecaster)
    return score_lockbox_predictions(config, champion, predictions, bars=bars, dataset=dataset)


def export_lockbox_dataset(
    bars: pd.DataFrame,
    dataset: pd.DataFrame,
    config: dict[str, Any],
    dest: str | Path,
) -> Path:
    """Write the panel the lockbox fit needs, including the lockbox months.

    The walk-forward export still stops before the lockbox. This file is only
    for the one champion run after the leaderboard has already picked the model.
    """
    from trading.features.features import feature_columns

    fold = lockbox_split(bars, config)
    targets = [f"target_{horizon}" for horizon in config["targets"]["horizons"]]
    columns = ["symbol", "timestamp", "is_decision", "eligible", *feature_columns(config), *targets]
    missing = [column for column in columns if column not in dataset.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    destination = Path(dest)
    destination.mkdir(parents=True, exist_ok=True)
    dataset.loc[:, columns].to_parquet(destination / "panel.parquet", index=False)
    payload = {
        "fold": fold.fold,
        "train_start": pd.Timestamp(fold.train_start).isoformat(),
        "train_end": pd.Timestamp(fold.train_end).isoformat(),
        "test_start": pd.Timestamp(fold.test_start).isoformat(),
        "test_end": pd.Timestamp(fold.test_end).isoformat(),
        "symbols": list(fold.symbols),
    }
    (destination / "lockbox.json").write_text(json.dumps(payload))
    return destination


def score_lockbox_predictions(
    config: dict[str, Any],
    champion: str,
    predictions: pd.DataFrame,
    bars: pd.DataFrame | None = None,
    dataset: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score a champion forecast on the lockbox and write champion v1.

    A one-fit lockbox file uses fold -1 and is scored as one window. A monthly
    walk-forward file is scored one lockbox month at a time, the same way the
    sequence models are scored.
    """
    _load_bars, _, assemble_dataset, _, _, _ = _model_helpers()
    if bars is None:
        bars = _load_bars(config)
    if dataset is None:
        dataset = assemble_dataset(bars, config)
    fold = lockbox_split(bars, config)
    if predictions.empty:
        raise ValueError(f"{champion} produced no lockbox predictions")
    predictions = predictions.copy()
    predictions["timestamp"] = pd.to_datetime(predictions["timestamp"])
    if predictions["timestamp"].min() < fold.test_start or predictions["timestamp"].max() >= fold.test_end:
        raise ValueError("lockbox predictions leave the lockbox window")
    predictions = _keep_traded_horizons(predictions, config)

    if _monthly_lockbox(predictions):
        metrics = _score_lockbox_months(predictions, bars, dataset, config, champion)
    else:
        metrics = _score_lockbox(predictions, bars, dataset, fold, config, champion)
    reports = resolve_path(config, "reports_dir")
    reports.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(reports / "champion_v1_lockbox_predictions.parquet", index=False)
    metrics.to_csv(reports / "champion_v1_lockbox.csv", index=False)
    _write_champion(config, champion, fold, metrics)
    logger.info("champion v1 %s lockbox pnl %.2f", champion, float(metrics["pnl"].sum()))
    return predictions, metrics


def _lightgbm_lockbox(dataset: pd.DataFrame, fold: Split, config: dict[str, Any]) -> pd.DataFrame:
    _, _, _, fold_frames, LightGBMModel, _ = _model_helpers()
    frames = []
    models_dir = resolve_path(config, "models_dir") / "champion_v1" / "lightgbm"
    for horizon in config["targets"]["horizons"]:
        train, test = fold_frames(dataset, fold, config, horizon)
        if train.empty or test.empty:
            logger.info("lockbox %s: nothing to fit", horizon)
            continue
        model = LightGBMModel(horizon, config)
        model.fit(train)
        model.save(models_dir / f"{horizon}.txt")
        predicted = model.predict(test)
        predicted["horizon"] = horizon
        predicted["fold"] = fold.fold
        frames.append(predicted)
    if not frames:
        return pd.DataFrame(columns=["symbol", "timestamp", "prediction", "horizon", "fold"])
    return pd.concat(frames, ignore_index=True)


def _library_lockbox(
    dataset: pd.DataFrame,
    fold: Split,
    config: dict[str, Any],
    name: str,
    forecaster: Any | None,
) -> pd.DataFrame:
    from trading.models.kaggle_train import collect_library_predictions

    written = collect_library_predictions(
        dataset,
        [fold],
        config,
        (name,),
        forecaster=forecaster,
    )
    return written[name]


def _keep_traded_horizons(predictions: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    known = set(config["targets"]["horizons"])
    kept = predictions.loc[predictions["horizon"].isin(known)].copy()
    if kept.empty:
        unknown = sorted(set(predictions["horizon"]) - known)
        raise ValueError(f"Predictions use horizons that are not traded: {unknown}")
    clocks = pd.to_datetime(kept["timestamp"]).dt.strftime("%H:%M")
    kept = kept.loc[clocks.isin(config["market"]["decision_times"])].copy()
    if kept.empty:
        raise ValueError("Predictions have no rows at the traded decision times")
    return kept


def _monthly_lockbox(predictions: pd.DataFrame) -> bool:
    folds = set(pd.to_numeric(predictions["fold"], errors="coerce").dropna().astype(int))
    return bool(folds) and folds != {LOCKBOX_FOLD}


def _score_lockbox(
    predictions: pd.DataFrame,
    bars: pd.DataFrame,
    dataset: pd.DataFrame,
    fold: Split,
    config: dict[str, Any],
    champion: str,
) -> pd.DataFrame:
    _, _metric_row, _, fold_frames, _, _ = _model_helpers()
    rows = []
    for horizon, group in predictions.groupby("horizon", sort=False):
        _, test = fold_frames(dataset, fold, config, str(horizon))
        actuals = test[["symbol", "timestamp", f"target_{horizon}"]].rename(
            columns={f"target_{horizon}": "actual"}
        )
        prices = bars[bars["symbol"].isin(fold.symbols)]
        trades = run_backtest(group, prices, str(horizon), config, model=champion)
        rows.append(_metric_row(fold, str(horizon), compute_metrics(group, actuals, trades, config)))
    if not rows:
        raise ValueError("No lockbox predictions to score")
    return pd.DataFrame(rows)


def _score_lockbox_months(
    predictions: pd.DataFrame,
    bars: pd.DataFrame,
    dataset: pd.DataFrame,
    config: dict[str, Any],
    champion: str,
) -> pd.DataFrame:
    rows = []
    stamps = pd.to_datetime(predictions["timestamp"])
    for fold in lockbox_month_splits(bars, config):
        month = predictions.loc[(stamps >= fold.test_start) & (stamps < fold.test_end)].copy()
        if month.empty:
            continue
        month["fold"] = fold.fold
        scored = _score_lockbox(month, bars, dataset, fold, config, champion)
        rows.append(scored)
    if not rows:
        raise ValueError("No lockbox predictions to score")
    return pd.concat(rows, ignore_index=True)


def _load_predictions(config: dict[str, Any], name: str) -> pd.DataFrame:
    path = resolve_path(config, "reports_dir") / f"{name}_predictions.parquet"
    if not path.is_file():
        raise ValueError(f"Missing predictions for {name}: {path}")
    return pd.read_parquet(path)


def _summarize(windows: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, horizon), group in windows.groupby(["model", "horizon"], sort=False):
        rows.append(_summary_row(model, str(horizon), group))
    for model, group in windows.groupby("model", sort=False):
        rows.append(_summary_row(model, "both", group))
    return pd.DataFrame(rows).loc[:, SUMMARY_COLUMNS]


def _summary_row(model: str, horizon: str, group: pd.DataFrame) -> dict[str, Any]:
    return {
        "model": model,
        "horizon": horizon,
        "n_windows": int(len(group)),
        "ic": float(group["ic"].mean()),
        "rank_ic": float(group["rank_ic"].mean()),
        "hit_rate": float(group["hit_rate"].mean()),
        "sharpe": float(group["sharpe"].mean()),
        "max_drawdown": float(group["max_drawdown"].min()),
        "turnover": float(group["turnover"].mean()),
        "pnl": float(group["pnl"].sum()),
        "costs": float(group["costs"].sum()),
        "gross_pnl": float(group["gross_pnl"].sum()),
        "n_trades": int(group["n_trades"].sum()),
        "n_days": int(group["n_days"].sum()),
    }


def _common_windows(windows: pd.DataFrame, names: list[str], horizons: list[str]) -> pd.DataFrame:
    keys = None
    for name in names:
        present = windows.loc[windows["model"] == name, ["fold", "horizon"]]
        have = set(zip(present["fold"], present["horizon"]))
        keys = have if keys is None else keys & have
    if not keys:
        raise ValueError("No walk-forward window is scored by every model")
    wanted = pd.DataFrame(list(keys), columns=["fold", "horizon"])
    common = windows.merge(wanted, on=["fold", "horizon"], how="inner")
    expected = {(fold, horizon) for fold in common["fold"].unique() for horizon in horizons}
    complete = {
        fold
        for fold in common["fold"].unique()
        if expected.issuperset({(fold, horizon) for horizon in horizons})
        and all((fold, horizon) in keys for horizon in horizons)
    }
    return common.loc[common["fold"].isin(complete)].reset_index(drop=True)


def _noise_check(common: pd.DataFrame) -> pd.DataFrame:
    rows = []
    models = list(dict.fromkeys(common["model"]))
    horizons = [*dict.fromkeys(common["horizon"]), "both"]
    for horizon in horizons:
        scoped = common if horizon == "both" else common.loc[common["horizon"] == horizon]
        monthly = (
            scoped.groupby(["model", "fold"], sort=True)["pnl"].sum().unstack("model")
        )
        for index, model_a in enumerate(models):
            for model_b in models[index + 1 :]:
                paired = monthly[[model_a, model_b]].dropna()
                diff = paired[model_a] - paired[model_b]
                t_stat, p_value = _paired_t(diff.to_numpy(dtype=float))
                rows.append({
                    "model_a": model_a,
                    "model_b": model_b,
                    "horizon": horizon,
                    "n_windows": int(len(diff)),
                    "mean_pnl_diff": float(diff.mean()) if len(diff) else float("nan"),
                    "t_stat": t_stat,
                    "p_value": p_value,
                    "distinguishable": bool(pd.notna(p_value) and p_value < NOISE_ALPHA),
                })
    return pd.DataFrame(rows).loc[:, NOISE_COLUMNS]


def _paired_t(diff: np.ndarray) -> tuple[float, float]:
    """Two-sided paired t-test. The p-value uses a normal tail, which is close at 40 months."""
    if len(diff) < 2:
        return float("nan"), float("nan")
    deviation = float(np.std(diff, ddof=1))
    if deviation == 0:
        if float(np.mean(diff)) == 0:
            return 0.0, 1.0
        return float("inf") if float(np.mean(diff)) > 0 else float("-inf"), 0.0
    t_stat = float(np.mean(diff) / (deviation / sqrt(len(diff))))
    p_value = float(2 * (1 - 0.5 * (1 + erf(abs(t_stat) / sqrt(2)))))
    return t_stat, p_value


def _pick_champion(common_pnl: dict[str, float], summary: pd.DataFrame) -> str:
    ranked = sorted(
        common_pnl,
        key=lambda name: (
            common_pnl[name],
            float(summary.loc[(summary["model"] == name) & (summary["horizon"] == "both"), "sharpe"].iloc[0]),
        ),
        reverse=True,
    )
    return ranked[0]


def _refuse_lockbox_windows(windows: pd.DataFrame, lockbox_start: pd.Timestamp) -> None:
    if windows.empty:
        return
    latest = pd.Timestamp(windows["test_end"].max())
    start = pd.Timestamp(lockbox_start)
    if latest.tzinfo is None and start.tzinfo is not None:
        latest = latest.tz_localize(start.tzinfo)
    if latest > start:
        raise ValueError("leaderboard windows reach the lockbox")


def _write_leaderboard(board: Leaderboard, config: dict[str, Any]) -> None:
    reports = resolve_path(config, "reports_dir")
    reports.mkdir(parents=True, exist_ok=True)
    board.summary.to_csv(reports / "leaderboard.csv", index=False)
    board.windows.to_csv(reports / "leaderboard_windows.csv", index=False)
    board.noise.to_csv(reports / "leaderboard_noise.csv", index=False)
    payload = {
        "champion": board.champion,
        "selection": "walk-forward months only, lockbox not used",
        "rank_metric": "net pnl after costs on windows scored by every model",
        "common_pnl": board.common_pnl,
        "cost_hurdle": bool(config["portfolio"].get("cost_hurdle")),
        "cost_hurdle_return": config["portfolio"].get("cost_hurdle_return"),
        "capital": config["portfolio"]["capital"],
    }
    (reports / "leaderboard_selection.json").write_text(json.dumps(payload, indent=2))


def _write_champion(
    config: dict[str, Any],
    champion: str,
    fold: Split,
    metrics: pd.DataFrame,
) -> None:
    reports = resolve_path(config, "reports_dir")
    selection_path = reports / "leaderboard_selection.json"
    selection = json.loads(selection_path.read_text()) if selection_path.is_file() else {}
    payload = {
        "name": "champion_v1",
        "model": champion,
        "horizons": list(config["targets"]["horizons"]),
        "lockbox_start": pd.Timestamp(fold.test_start).isoformat(),
        "lockbox_end": pd.Timestamp(fold.test_end).isoformat(),
        "lockbox_pnl": float(metrics["pnl"].sum()),
        "lockbox_costs": float(metrics["costs"].sum()),
        "walk_forward": selection,
    }
    (reports / "champion_v1.json").write_text(json.dumps(payload, indent=2))
    models = resolve_path(config, "models_dir")
    models.mkdir(parents=True, exist_ok=True)
    (models / "champion_v1.json").write_text(json.dumps({"model": champion, "version": "champion_v1"}, indent=2))


def _calendar_days(bars: pd.DataFrame, config: dict[str, Any], tz: ZoneInfo) -> pd.DatetimeIndex:
    reference = config["validation"]["calendar_reference"]
    pool = bars[bars["symbol"] == reference] if (bars["symbol"] == reference).any() else bars
    stamps = pd.to_datetime(pool["timestamp"])
    if stamps.dt.tz is None:
        stamps = stamps.dt.tz_localize(tz)
    else:
        stamps = stamps.dt.tz_convert(tz)
    return pd.DatetimeIndex(sorted(stamps.dt.normalize().unique()))


def main() -> None:
    config = load_config()
    setup_logging(config["logging"]["level"], resolve_path(config, "logs_dir") / "leaderboard.log")
    _load_bars, _, assemble_dataset, _, _, _ = _model_helpers()
    bars = _load_bars(config)
    logger.info("loaded %d bars for %d symbols", len(bars), bars["symbol"].nunique())
    dataset = assemble_dataset(bars, config)
    board = build_leaderboard(config, bars=bars, dataset=dataset)
    print(board.summary.to_string(index=False))
    print("champion", board.champion)
    print(board.noise.to_string(index=False))
    _, metrics = run_champion_lockbox(config, board.champion, bars=bars, dataset=dataset)
    print(metrics.to_string(index=False))
    print("lockbox pnl", float(metrics["pnl"].sum()))


if __name__ == "__main__":
    main()
