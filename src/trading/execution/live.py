"""Hourly live loop: fetch, validate, predict, and paper trade.

Each call handles one bar clock. A second call for the same clock returns the
stored result and does not trade again. NSE holidays are skipped when Nifty
has no bar for that session.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timedelta
from typing import Any, Callable
from zoneinfo import ZoneInfo

import pandas as pd

from trading.alerts.telegram import send_alert
from trading.config import load_config, resolve_path
from trading.data.live_fetch import (
    fetch_live_bars,
    load_all_bars,
    session_bars,
    top_up_history,
    validate_live_bars,
)
from trading.execution.paper_broker import PaperBroker
from trading.logging_setup import setup_logging
from trading.models.baseline import assemble_dataset
from trading.models.champion import ChampionPredictor, Predictor, load_pointer

logger = logging.getLogger("trading.execution.live")

FetchFn = Callable[[dict[str, Any], pd.Timestamp], tuple[pd.DataFrame, dict[str, str]]]

_LIVE_SCHEMA = """
CREATE TABLE IF NOT EXISTS hour_runs (
    bar_time TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    detail TEXT,
    finished_at TEXT
);
CREATE TABLE IF NOT EXISTS signals (
    symbol TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    horizon TEXT NOT NULL,
    prediction REAL NOT NULL,
    PRIMARY KEY (symbol, timestamp, horizon)
);
CREATE TABLE IF NOT EXISTS daily_pnl (
    session TEXT PRIMARY KEY,
    live_pnl REAL NOT NULL,
    backtest_pnl REAL NOT NULL,
    gap REAL NOT NULL,
    n_trades INTEGER NOT NULL,
    detail TEXT
);
CREATE TABLE IF NOT EXISTS health (
    checked_at TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    detail TEXT
);
"""


def run_hour(
    config: dict[str, Any],
    as_of: pd.Timestamp | datetime | str | None = None,
    fetcher: FetchFn | None = None,
    predictor: Predictor | None = None,
    fetch: bool = True,
) -> dict[str, Any]:
    """Run one live hour. Safe to call twice for the same bar clock."""
    stamp = bar_clock(config, as_of)
    store = LiveStore(config)
    try:
        previous = store.hour_run(stamp)
        if previous is not None and previous["status"] in {"done", "skipped"}:
            logger.info("%s already finished with status %s", stamp, previous["status"])
            return previous

        clock = stamp.strftime("%H:%M")
        if clock not in config["market"]["bar_times"]:
            result = store.finish(stamp, "skipped", "not a bar clock")
            return result

        if fetch:
            bars, errors = (fetcher or _default_fetch)(config, stamp)
        else:
            bars = _cut_bars(load_all_bars(config), stamp)
            errors = {}

        hour = session_bars(bars, stamp)
        nifty = config["features"]["nifty_symbol"]
        if hour.empty or nifty not in set(hour["symbol"]):
            reason = "NSE holiday or missing Nifty bar"
            if errors:
                reason = f"{reason}; fetch errors: {len(errors)}"
            logger.info("%s skipped: %s", stamp, reason)
            send_alert(config, f"{stamp}: skipped ({reason})")
            return store.finish(stamp, "skipped", reason)

        quality = validate_live_bars(bars, config)
        failed = quality.loc[quality["status"] == "fail", "symbol"].tolist() if not quality.empty else []
        if nifty in failed:
            reason = "Nifty bars failed validation"
            send_alert(config, f"{stamp}: {reason}")
            return store.finish(stamp, "failed", reason)

        broker = PaperBroker(config)
        try:
            broker.on_bar(hour)
            traded = []
            if clock in config["market"]["decision_times"]:
                dataset = assemble_dataset(bars, config)
                model = predictor or _load_predictor(config)
                for horizon in config["targets"]["horizons"]:
                    predicted = model.predict_hour(dataset, stamp, horizon)
                    if predicted.empty:
                        continue
                    predicted = predicted.copy()
                    predicted["timestamp"] = stamp
                    store.save_signals(predicted, horizon)
                    broker.submit(predicted.loc[:, ["symbol", "timestamp", "prediction"]], horizon)
                    traded.append(horizon)
            detail = {
                "clock": clock,
                "symbols": int(hour["symbol"].nunique()),
                "horizons": traded,
                "fetch_errors": sorted(errors),
                "failed_symbols": failed,
                "realized_pnl": broker.realized_pnl(),
            }
        finally:
            broker.close()

        if clock in config["market"]["decision_times"]:
            send_alert(config, f"{stamp}: paper decisions for {', '.join(traded) or 'no horizon'}")
        return store.finish(stamp, "done", json.dumps(detail))
    finally:
        store.close()


def run_morning(config: dict[str, Any], as_of: pd.Timestamp | datetime | str | None = None) -> dict[str, Any]:
    """Backfill missing bars, load the champion, and write a health check."""
    stamp = _now(config, as_of)
    errors = top_up_history(config, through=stamp.date() - timedelta(days=1))
    pointer = load_pointer(config)
    missing = []
    if pointer["model"] == "lightgbm":
        for horizon in config["targets"]["horizons"]:
            path = resolve_path(config, "models_dir") / pointer["version"] / "lightgbm" / f"{horizon}.txt"
            if not path.is_file():
                missing.append(str(path))
    else:
        for horizon in config["targets"]["horizons"]:
            path = resolve_path(config, "models_dir") / pointer["version"] / pointer["model"] / horizon
            if not path.is_dir():
                missing.append(str(path))
    status = "ok" if not errors and not missing else "warn"
    detail = {"fetch_errors": errors, "missing_weights": missing, "champion": pointer}
    store = LiveStore(config)
    try:
        store.save_health(stamp, status, json.dumps(detail, default=str))
    finally:
        store.close()
    if status != "ok":
        send_alert(config, f"Morning health {status}: {detail}")
    logger.info("morning health %s", status)
    return {"status": status, **detail}


def run_session(
    config: dict[str, Any],
    day: str | pd.Timestamp,
    fetcher: FetchFn | None = None,
    predictor: Predictor | None = None,
    fetch: bool = False,
) -> list[dict[str, Any]]:
    """Walk every bar clock of one session through `run_hour`."""
    tz = ZoneInfo(config["project"]["timezone"])
    session = pd.Timestamp(day)
    if session.tzinfo is None:
        session = session.tz_localize(tz)
    else:
        session = session.tz_convert(tz)
    results = []
    for clock in config["market"]["bar_times"]:
        hour, minute = (int(part) for part in clock.split(":"))
        stamp = session.normalize() + pd.Timedelta(hours=hour, minutes=minute)
        results.append(run_hour(config, stamp, fetcher=fetcher, predictor=predictor, fetch=fetch))
    return results


def bar_clock(config: dict[str, Any], as_of: pd.Timestamp | datetime | str | None = None) -> pd.Timestamp:
    """Snap `as_of` down to the latest bar clock that has already closed."""
    stamp = _now(config, as_of)
    clocks = config["market"]["bar_times"]
    chosen = None
    for clock in clocks:
        hour, minute = (int(part) for part in clock.split(":"))
        candidate = stamp.normalize() + pd.Timedelta(hours=hour, minutes=minute)
        if candidate <= stamp:
            chosen = candidate
    if chosen is None:
        return stamp.normalize() + pd.Timedelta(hours=9, minutes=15)
    return chosen


class LiveStore:
    def __init__(self, config: dict[str, Any]) -> None:
        self._path = resolve_path(config, "db_path")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self._path)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_LIVE_SCHEMA)
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    def hour_run(self, stamp: pd.Timestamp) -> dict[str, Any] | None:
        row = self._db.execute(
            "SELECT bar_time, status, detail, finished_at FROM hour_runs WHERE bar_time = ?",
            (_stamp_text(stamp),),
        ).fetchone()
        if row is None:
            return None
        return dict(row)

    def finish(self, stamp: pd.Timestamp, status: str, detail: str) -> dict[str, Any]:
        finished = datetime.now(ZoneInfo("Asia/Kolkata")).isoformat()
        self._db.execute(
            """
            INSERT INTO hour_runs (bar_time, status, detail, finished_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(bar_time) DO UPDATE SET
                status = excluded.status,
                detail = excluded.detail,
                finished_at = excluded.finished_at
            """,
            (_stamp_text(stamp), status, detail, finished),
        )
        self._db.commit()
        return {"bar_time": _stamp_text(stamp), "status": status, "detail": detail, "finished_at": finished}

    def save_signals(self, predictions: pd.DataFrame, horizon: str) -> None:
        for row in predictions.itertuples(index=False):
            self._db.execute(
                """
                INSERT OR REPLACE INTO signals (symbol, timestamp, horizon, prediction)
                VALUES (?, ?, ?, ?)
                """,
                (str(row.symbol), _stamp_text(pd.Timestamp(row.timestamp)), horizon, float(row.prediction)),
            )
        self._db.commit()

    def signals(self, day: pd.Timestamp | None = None) -> pd.DataFrame:
        frame = pd.read_sql_query("SELECT * FROM signals ORDER BY timestamp, horizon, symbol", self._db)
        if frame.empty:
            return pd.DataFrame(columns=["symbol", "timestamp", "horizon", "prediction"])
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
        if day is not None:
            session = pd.Timestamp(day).tz_convert(frame["timestamp"].dt.tz) if pd.Timestamp(day).tzinfo else pd.Timestamp(day)
            frame = frame.loc[frame["timestamp"].dt.normalize() == pd.Timestamp(session).normalize()]
        return frame.reset_index(drop=True)

    def save_health(self, stamp: pd.Timestamp, status: str, detail: str) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO health (checked_at, status, detail) VALUES (?, ?, ?)",
            (_stamp_text(stamp), status, detail),
        )
        self._db.commit()

    def save_daily(self, session: str, live_pnl: float, backtest_pnl: float, n_trades: int, detail: str) -> None:
        self._db.execute(
            """
            INSERT OR REPLACE INTO daily_pnl (session, live_pnl, backtest_pnl, gap, n_trades, detail)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (session, live_pnl, backtest_pnl, live_pnl - backtest_pnl, n_trades, detail),
        )
        self._db.commit()


def _default_fetch(config: dict[str, Any], stamp: pd.Timestamp) -> tuple[pd.DataFrame, dict[str, str]]:
    return fetch_live_bars(config, stamp)


def _load_predictor(config: dict[str, Any]) -> ChampionPredictor:
    predictor = ChampionPredictor(config)
    predictor.load()
    return predictor


def _cut_bars(bars: pd.DataFrame, stamp: pd.Timestamp) -> pd.DataFrame:
    if bars.empty:
        return bars
    stamps = pd.to_datetime(bars["timestamp"])
    return bars.loc[stamps <= stamp].reset_index(drop=True)


def _now(config: dict[str, Any], as_of: pd.Timestamp | datetime | str | None) -> pd.Timestamp:
    tz = ZoneInfo(config["project"]["timezone"])
    if as_of is None:
        return pd.Timestamp(datetime.now(tz))
    stamp = pd.Timestamp(as_of)
    if stamp.tzinfo is None:
        return stamp.tz_localize(tz)
    return stamp.tz_convert(tz)


def _stamp_text(stamp: pd.Timestamp) -> str:
    return pd.Timestamp(stamp).isoformat()


def main() -> None:
    config = load_config()
    setup_logging(config["logging"]["level"], resolve_path(config, "logs_dir") / "live.log")
    result = run_hour(config)
    print(json.dumps(result, default=str))


if __name__ == "__main__":
    main()
