"""Fetch the bars the live loop needs, with Yahoo as the backup source.

Historical Upstox candles stop at yesterday. Today's session comes from the
intraday endpoint. A failed Upstox call falls back to Yahoo for that symbol.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from trading.config import resolve_path
from trading.data.store import load_bars, save_bars
from trading.data.universe import get_universe
from trading.data.upstox import UpstoxError, fetch_candles, fetch_intraday_candles
from trading.data.validate import trading_calendar, validate_bars
from trading.data.yahoo import YahooError, fetch_yahoo_bars

logger = logging.getLogger("trading.data.live_fetch")

UNIVERSE_FILE = "universe.csv"


def load_universe_table(config: dict[str, Any], refresh: bool = False) -> pd.DataFrame:
    """Read the stored universe, downloading it when the file is missing or a refresh is asked."""
    path = resolve_path(config, "data_dir") / UNIVERSE_FILE
    if refresh or not path.is_file():
        universe = get_universe(config)
        path.parent.mkdir(parents=True, exist_ok=True)
        universe.to_csv(path, index=False)
        return universe
    return pd.read_csv(path)


def top_up_history(config: dict[str, Any], through: date | None = None, max_workers: int = 4) -> dict[str, str]:
    """Fetch missing historical bars through `through` (yesterday by default)."""
    tz = ZoneInfo(config["project"]["timezone"])
    end = through or (datetime.now(tz).date() - timedelta(days=1))
    history_start = date.fromisoformat(config["data"]["history_start"])
    universe = load_universe_table(config)
    errors: dict[str, str] = {}
    rows = universe.to_dict("records")
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(_top_up_symbol, row, history_start, end, config, errors)
            for row in rows
        ]
        for future in as_completed(futures):
            future.result()
    return errors


def fetch_live_bars(
    config: dict[str, Any],
    as_of: pd.Timestamp,
    max_workers: int = 4,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Top up history, fetch today's session, and return bars at or before `as_of`."""
    stamp = _as_ist(as_of, config)
    today = stamp.date()
    errors = top_up_history(config, through=today - timedelta(days=1))
    universe = load_universe_table(config)
    session_errors: dict[str, str] = {}
    rows = universe.to_dict("records")
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_fetch_today, row, today, config, session_errors) for row in rows]
        for future in as_completed(futures):
            future.result()
    errors.update(session_errors)
    bars = load_all_bars(config)
    if bars.empty:
        return bars, errors
    stamps = pd.to_datetime(bars["timestamp"])
    return bars.loc[stamps <= stamp].reset_index(drop=True), errors


def load_all_bars(config: dict[str, Any]) -> pd.DataFrame:
    frames = []
    for path in sorted(resolve_path(config, "bars_dir").glob("*.parquet")):
        frame = pd.read_parquet(path)
        frame["symbol"] = path.stem
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["symbol", "timestamp", "open", "high", "low", "close", "volume", "oi"])
    return pd.concat(frames, ignore_index=True)


def validate_live_bars(bars: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Validate each symbol against the Nifty calendar built from `bars`."""
    universe = load_universe_table(config)
    reference = config["validation"]["calendar_reference"]
    nifty = bars.loc[bars["symbol"] == reference]
    calendar = trading_calendar(nifty) if not nifty.empty else None
    reports = []
    kinds = dict(zip(universe["symbol"], universe["kind"]))
    for symbol, group in bars.groupby("symbol", sort=False):
        kind = kinds.get(symbol, "stock")
        symbol_calendar = None if symbol == reference else calendar
        reports.append(validate_bars(group.drop(columns=["symbol"]), symbol, kind, config, symbol_calendar))
    return pd.DataFrame(reports)


def session_bars(bars: pd.DataFrame, stamp: pd.Timestamp) -> pd.DataFrame:
    stamps = pd.to_datetime(bars["timestamp"])
    return bars.loc[stamps == stamp].reset_index(drop=True)


def _top_up_symbol(
    row: dict[str, Any],
    history_start: date,
    end: date,
    config: dict[str, Any],
    errors: dict[str, str],
) -> None:
    symbol = row["symbol"]
    try:
        existing = load_bars(symbol, config)
        start = history_start if existing.empty else existing["timestamp"].max().date()
        if start > end:
            return
        bars = _download_history(row, start, end, config)
        if not bars.empty:
            save_bars(symbol, bars, config)
    except Exception as exc:
        logger.error("%s: history top-up failed: %s", symbol, exc)
        errors[symbol] = str(exc)


def _fetch_today(row: dict[str, Any], today: date, config: dict[str, Any], errors: dict[str, str]) -> None:
    symbol = row["symbol"]
    try:
        bars = _download_today(row, today, config)
        if not bars.empty:
            save_bars(symbol, bars, config)
    except Exception as exc:
        logger.error("%s: today's fetch failed: %s", symbol, exc)
        errors[symbol] = str(exc)


def _download_history(row: dict[str, Any], start: date, end: date, config: dict[str, Any]) -> pd.DataFrame:
    session = requests.Session()
    try:
        return fetch_candles(row["instrument_key"], start, end, config, session)
    except (UpstoxError, requests.RequestException) as exc:
        logger.warning("%s: Upstox history failed (%s); trying Yahoo", row["symbol"], exc)
        return fetch_yahoo_bars(row["symbol"], start, end, config, session)


def _download_today(row: dict[str, Any], today: date, config: dict[str, Any]) -> pd.DataFrame:
    session = requests.Session()
    try:
        bars = fetch_intraday_candles(row["instrument_key"], config, session)
        if bars.empty:
            return bars
        stamps = pd.to_datetime(bars["timestamp"])
        return bars.loc[stamps.dt.date == today].reset_index(drop=True)
    except (UpstoxError, requests.RequestException) as exc:
        logger.warning("%s: Upstox intraday failed (%s); trying Yahoo", row["symbol"], exc)
        try:
            return fetch_yahoo_bars(row["symbol"], today, today, config, session)
        except YahooError:
            raise


def _as_ist(stamp: pd.Timestamp, config: dict[str, Any]) -> pd.Timestamp:
    tz = ZoneInfo(config["project"]["timezone"])
    value = pd.Timestamp(stamp)
    if value.tzinfo is None:
        return value.tz_localize(tz)
    return value.tz_convert(tz)
