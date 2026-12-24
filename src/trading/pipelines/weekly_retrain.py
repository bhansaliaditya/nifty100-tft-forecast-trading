"""Monthly challenger training and the champion promotion gate.

The challenger is scored on the most recent finished window after costs.
It replaces the champion only when it beats the champion by `min_improvement`.
Every decision is written to SQLite with the reason.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from trading.alerts.telegram import send_alert
from trading.config import load_config, resolve_path
from trading.data.live_fetch import load_all_bars, top_up_history
from trading.eval.backtest import run_backtest
from trading.eval.splits import Split
from trading.logging_setup import setup_logging
from trading.models.baseline import assemble_dataset, fold_frames
from trading.models.champion import fit_production_champion, load_pointer
from trading.models.kaggle_train import collect_library_predictions
from trading.models.lgbm import LightGBMModel
from trading.pipelines.kaggle_sync import (
    download_kernel_output,
    export_live_panel,
    package_code,
    prepare_kernel_folder,
    push_kernel,
    upload_dataset,
    wait_for_kernel,
    write_live_dataset_metadata,
)

logger = logging.getLogger("trading.pipelines.weekly_retrain")

REGISTRY_SCHEMA = """
CREATE TABLE IF NOT EXISTS retrain_decisions (
    decided_at TEXT PRIMARY KEY,
    champion TEXT NOT NULL,
    challenger TEXT NOT NULL,
    champion_pnl REAL,
    challenger_pnl REAL,
    margin REAL,
    promoted INTEGER NOT NULL,
    reason TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS model_registry (
    version TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    trained_through TEXT,
    promoted INTEGER NOT NULL,
    metrics TEXT
);
"""


def recent_window(bars: pd.DataFrame, config: dict[str, Any], sessions: int = 10) -> Split:
    """Last `sessions` finished trading days, trained on the prior rolling window."""
    tz = ZoneInfo(config["project"]["timezone"])
    reference = config["validation"]["calendar_reference"]
    pool = bars.loc[bars["symbol"] == reference, "timestamp"]
    stamps = pd.to_datetime(pool)
    if stamps.dt.tz is None:
        stamps = stamps.dt.tz_localize(tz)
    else:
        stamps = stamps.dt.tz_convert(tz)
    days = pd.DatetimeIndex(sorted(stamps.dt.normalize().unique()))
    if len(days) < sessions + 2:
        raise ValueError("Not enough trading days for a recent retrain window")
    test_days = days[-sessions:]
    test_start = test_days[0]
    test_end = (test_days[-1] + pd.Timedelta(days=1)).normalize()
    embargo = int(config["evaluation"]["embargo_trading_days"])
    test_pos = int(days.get_indexer([test_start])[0])
    train_pos = test_pos - embargo - 1
    if train_pos < 0:
        raise ValueError("Not enough history before the recent window")
    train_end_day = days[train_pos]
    window_start = train_end_day - pd.DateOffset(months=int(config["evaluation"]["train_months"]))
    later = days[days >= window_start.normalize()]
    train_start = later[0]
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
        fold=0,
        train_start=train_start,
        train_end=(train_end_day + pd.Timedelta(days=1)).normalize(),
        test_start=test_start,
        test_end=test_end,
        symbols=symbols,
    )


def incumbent_window(bars: pd.DataFrame, config: dict[str, Any], recent: Split) -> Split:
    """Champion v1 training cutoff: the lockbox start used when the champion was chosen."""
    reports = resolve_path(config, "reports_dir") / "champion_v1.json"
    if reports.is_file():
        payload = json.loads(reports.read_text())
        lockbox_start = pd.Timestamp(payload["lockbox_start"])
    else:
        lockbox_start = recent.test_start
    tz = ZoneInfo(config["project"]["timezone"])
    if lockbox_start.tzinfo is None:
        lockbox_start = lockbox_start.tz_localize(tz)
    reference = config["validation"]["calendar_reference"]
    stamps = pd.to_datetime(bars.loc[bars["symbol"] == reference, "timestamp"])
    days = pd.DatetimeIndex(sorted(stamps.dt.normalize().unique()))
    before = days[days < lockbox_start]
    if len(before) == 0:
        raise ValueError("No trading days before the champion lockbox")
    embargo = int(config["evaluation"]["embargo_trading_days"])
    train_end_day = before[-(embargo + 1)] if len(before) > embargo else before[-1]
    window_start = train_end_day - pd.DateOffset(months=int(config["evaluation"]["train_months"]))
    later = days[days >= window_start.normalize()]
    return Split(
        fold=-1,
        train_start=later[0],
        train_end=(train_end_day + pd.Timedelta(days=1)).normalize(),
        test_start=recent.test_start,
        test_end=recent.test_end,
        symbols=recent.symbols,
    )


def score_window(
    predictions: pd.DataFrame,
    bars: pd.DataFrame,
    dataset: pd.DataFrame,
    fold: Split,
    config: dict[str, Any],
    model: str | None = None,
) -> dict[str, float]:
    """Net P&L after costs for each horizon and the combined book."""
    totals = {"pnl": 0.0, "costs": 0.0, "n_trades": 0.0}
    prices = bars.loc[bars["symbol"].isin(fold.symbols)]
    for horizon, group in predictions.groupby("horizon", sort=False):
        trades = run_backtest(group, prices, str(horizon), config, model=model)
        totals["pnl"] += 0.0 if trades.empty else float(trades["net_pnl"].sum())
        totals["costs"] += 0.0 if trades.empty else float(trades["cost"].sum())
        totals["n_trades"] += 0.0 if trades.empty else float(len(trades))
        totals[f"{horizon}_pnl"] = 0.0 if trades.empty else float(trades["net_pnl"].sum())
    return totals


def promotion_decision(
    champion_pnl: float,
    challenger_pnl: float,
    min_improvement: float,
) -> tuple[bool, str]:
    if min_improvement is None:
        raise ValueError("retrain.min_improvement must be set before a promotion decision")
    gap = challenger_pnl - champion_pnl
    if gap > float(min_improvement):
        return True, (
            f"challenger net P&L {challenger_pnl:.2f} beat champion {champion_pnl:.2f} "
            f"by {gap:.2f}, above the {float(min_improvement):.2f} margin"
        )
    return False, (
        f"challenger net P&L {challenger_pnl:.2f} did not beat champion {champion_pnl:.2f} "
        f"by more than {float(min_improvement):.2f} (gap {gap:.2f})"
    )


def local_lightgbm_predictions(dataset: pd.DataFrame, fold: Split, config: dict[str, Any]) -> pd.DataFrame:
    frames = []
    for horizon in config["targets"]["horizons"]:
        train, test = fold_frames(dataset, fold, config, horizon)
        if train.empty or test.empty:
            continue
        model = LightGBMModel(horizon, config)
        model.fit(train)
        predicted = model.predict(test)
        predicted["horizon"] = horizon
        predicted["fold"] = fold.fold
        frames.append(predicted)
    if not frames:
        return pd.DataFrame(columns=["symbol", "timestamp", "prediction", "horizon", "fold"])
    return pd.concat(frames, ignore_index=True)


def build_job(bars: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    recent = recent_window(bars, config)
    incumbent = incumbent_window(bars, config, recent)
    pointer = load_pointer(config)
    return {
        "champion": pointer["model"],
        "version": pointer["version"],
        "recent": _split_payload(recent),
        "incumbent": _split_payload(incumbent),
        "challenger": _split_payload(recent),
        "production_as_of": pd.Timestamp(recent.test_end).isoformat(),
    }


def run_weekly(
    config: dict[str, Any],
    use_kaggle: bool = True,
    forecaster=None,
) -> dict[str, Any]:
    """Run one retrain cycle and record the promotion decision."""
    margin = config["retrain"]["min_improvement"]
    if margin is None:
        raise ValueError("retrain.min_improvement must be set before Phase 11")

    top_up_history(config)
    bars = load_all_bars(config)
    dataset = assemble_dataset(bars, config)
    job = build_job(bars, config)
    recent = _split_from_payload(job["recent"])
    incumbent = _split_from_payload(job["incumbent"])
    pointer = load_pointer(config)

    work = resolve_path(config, "data_dir") / "kaggle_upload" / "weekly"
    export_live_panel(dataset, config, work / "live", job)
    write_live_dataset_metadata(work / "live")
    package_code(config, work / "code")
    prepare_kernel_folder(config, work / "kernel")

    if use_kaggle:
        upload_dataset(work / "code", "weekly code refresh")
        upload_dataset(work / "live", "weekly live panel")
        push_kernel(work / "kernel")
        status = wait_for_kernel()
        if status != "COMPLETE":
            raise RuntimeError(f"Weekly Kaggle kernel finished with status {status}")
        output = download_kernel_output(work / "output")
        champion_pred = _read_predictions(output, "incumbent_predictions.parquet")
        challenger_pred = _read_predictions(output, "challenger_predictions.parquet")
        _install_production_weights(output, config, pointer)
    else:
        champion_pred = _local_library_or_lgbm(dataset, incumbent, config, pointer["model"], forecaster)
        challenger_pred = _local_library_or_lgbm(dataset, recent, config, pointer["model"], forecaster)
        fit_production_champion(dataset, config, pd.Timestamp(job["production_as_of"]))

    champion_score = score_window(champion_pred, bars, dataset, recent, config, model=pointer["model"])
    challenger_score = score_window(challenger_pred, bars, dataset, recent, config, model=pointer["model"])
    promoted, reason = promotion_decision(champion_score["pnl"], challenger_score["pnl"], float(margin))
    if promoted:
        _promote(config, pointer, challenger_score)
    record = {
        "champion": pointer["model"],
        "challenger": pointer["model"],
        "champion_pnl": champion_score["pnl"],
        "challenger_pnl": challenger_score["pnl"],
        "margin": float(margin),
        "promoted": promoted,
        "reason": reason,
        "window_start": pd.Timestamp(recent.test_start).isoformat(),
        "window_end": pd.Timestamp(recent.test_end).isoformat(),
        "champion_score": champion_score,
        "challenger_score": challenger_score,
    }
    _record_decision(config, record)
    reports = resolve_path(config, "reports_dir")
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "retrain_decision.json").write_text(json.dumps(record, indent=2, default=str))
    champion_pred.to_parquet(reports / "retrain_incumbent_predictions.parquet", index=False)
    challenger_pred.to_parquet(reports / "retrain_challenger_predictions.parquet", index=False)
    send_alert(config, f"Retrain {'promoted' if promoted else 'kept champion'}: {reason}")
    logger.info("retrain decision: %s", reason)
    return record


def _local_library_or_lgbm(dataset, fold, config, name, forecaster):
    if name == "lightgbm":
        return local_lightgbm_predictions(dataset, fold, config)
    written = collect_library_predictions(dataset, [fold], config, (name,), forecaster=forecaster)
    return written[name]


def _read_predictions(folder: Path, name: str) -> pd.DataFrame:
    matches = list(Path(folder).rglob(name))
    if not matches:
        raise FileNotFoundError(f"Kaggle output is missing {name}")
    return pd.read_parquet(matches[0])


def _install_production_weights(output: Path, config: dict[str, Any], pointer: dict[str, Any]) -> None:
    destination = resolve_path(config, "models_dir") / pointer["version"] / pointer["model"]
    destination.mkdir(parents=True, exist_ok=True)
    found = False
    for horizon in config["targets"]["horizons"]:
        matches = list(Path(output).rglob(f"production/{pointer['model']}/{horizon}"))
        if not matches:
            matches = [path for path in Path(output).rglob(horizon) if path.is_dir() and "production" in str(path)]
        if not matches:
            continue
        source = matches[0]
        target = destination / horizon
        if target.exists():
            import shutil
            shutil.rmtree(target)
        import shutil
        shutil.copytree(source, target)
        found = True
    if not found:
        logger.warning("Kaggle output had no production weights; live loop still needs a local fit")


def _promote(config: dict[str, Any], pointer: dict[str, Any], metrics: dict[str, float]) -> None:
    version = f"champion_{datetime.now(ZoneInfo(config['project']['timezone'])).strftime('%Y%m%d')}"
    source = resolve_path(config, "models_dir") / pointer["version"] / pointer["model"]
    dest = resolve_path(config, "models_dir") / version / pointer["model"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if source.exists():
        import shutil
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(source, dest)
    payload = {"model": pointer["model"], "version": version}
    (resolve_path(config, "models_dir") / "champion_v1.json").write_text(json.dumps(payload, indent=2))
    db = sqlite3.connect(resolve_path(config, "db_path"))
    try:
        db.executescript(REGISTRY_SCHEMA)
        db.execute(
            """
            INSERT OR REPLACE INTO model_registry (version, model, trained_through, promoted, metrics)
            VALUES (?, ?, ?, 1, ?)
            """,
            (version, pointer["model"], datetime.now().isoformat(), json.dumps(metrics)),
        )
        db.commit()
    finally:
        db.close()


def _record_decision(config: dict[str, Any], record: dict[str, Any]) -> None:
    path = resolve_path(config, "db_path")
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    try:
        db.executescript(REGISTRY_SCHEMA)
        db.execute(
            """
            INSERT OR REPLACE INTO retrain_decisions (
                decided_at, champion, challenger, champion_pnl, challenger_pnl, margin, promoted, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(ZoneInfo(config["project"]["timezone"])).isoformat(),
                record["champion"],
                record["challenger"],
                record["champion_pnl"],
                record["challenger_pnl"],
                record["margin"],
                int(record["promoted"]),
                record["reason"],
            ),
        )
        db.commit()
    finally:
        db.close()


def _split_payload(fold: Split) -> dict[str, Any]:
    return {
        "fold": fold.fold,
        "train_start": pd.Timestamp(fold.train_start).isoformat(),
        "train_end": pd.Timestamp(fold.train_end).isoformat(),
        "test_start": pd.Timestamp(fold.test_start).isoformat(),
        "test_end": pd.Timestamp(fold.test_end).isoformat(),
        "symbols": list(fold.symbols),
    }


def _split_from_payload(payload: dict[str, Any]) -> Split:
    return Split(
        fold=int(payload["fold"]),
        train_start=pd.Timestamp(payload["train_start"]),
        train_end=pd.Timestamp(payload["train_end"]),
        test_start=pd.Timestamp(payload["test_start"]),
        test_end=pd.Timestamp(payload["test_end"]),
        symbols=tuple(payload["symbols"]),
    )


def main() -> None:
    config = load_config()
    setup_logging(config["logging"]["level"], resolve_path(config, "logs_dir") / "weekly.log")
    print(json.dumps(run_weekly(config), default=str, indent=2))


if __name__ == "__main__":
    main()
