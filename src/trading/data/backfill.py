import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from trading.config import load_config, resolve_path
from trading.data.store import load_bars, save_bars
from trading.data.universe import get_universe
from trading.data.upstox import fetch_candles
from trading.data.validate import trading_calendar, validate_bars
from trading.logging_setup import setup_logging

logger = logging.getLogger("trading.data.backfill")

REPORT_FILE = "quality_report.csv"
UNIVERSE_FILE = "universe.csv"


def backfill_all(config: dict[str, Any], max_workers: int = 4) -> pd.DataFrame:
    """Download or top up hourly bars for the whole universe, validate them, and write the quality report.

    Re-running only fetches from the last stored day onwards. Returns the quality report.
    """
    tz = ZoneInfo(config["project"]["timezone"])
    end = datetime.now(tz).date() - timedelta(days=1)
    history_start = date.fromisoformat(config["data"]["history_start"])

    universe = get_universe(config)
    data_dir = resolve_path(config, "data_dir")
    data_dir.mkdir(parents=True, exist_ok=True)
    universe.to_csv(data_dir / UNIVERSE_FILE, index=False)

    reference = config["validation"]["calendar_reference"]
    rows = universe.to_dict("records")
    rows.sort(key=lambda r: r["symbol"] != reference)

    errors: dict[str, str] = {}
    _update_symbol(rows[0], history_start, end, config, errors)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_update_symbol, row, history_start, end, config, errors) for row in rows[1:]]
        for done, future in enumerate(as_completed(futures), start=2):
            future.result()
            if done % 10 == 0 or done == len(rows):
                logger.info("Progress: %d/%d instruments", done, len(rows))

    calendar = trading_calendar(load_bars(reference, config))
    reports = []
    for row in rows:
        symbol = row["symbol"]
        if symbol in errors:
            reports.append({"symbol": symbol, "kind": row["kind"], "status": "fail",
                            "examples": f"download error: {errors[symbol]}"})
            continue
        # The reference defines the calendar, so it is checked against the regular schedule instead.
        symbol_calendar = None if symbol == reference else calendar
        reports.append(validate_bars(load_bars(symbol, config), symbol, row["kind"], config, symbol_calendar))

    report = pd.DataFrame(reports).sort_values(["kind", "symbol"], ascending=[False, True])
    reports_dir = resolve_path(config, "reports_dir")
    reports_dir.mkdir(parents=True, exist_ok=True)
    report.to_csv(reports_dir / REPORT_FILE, index=False)

    logger.info("Quality report: %s", report["status"].value_counts().to_dict())
    return report


def _update_symbol(
    row: dict[str, Any], history_start: date, end: date, config: dict[str, Any], errors: dict[str, str]
) -> None:
    symbol = row["symbol"]
    try:
        existing = load_bars(symbol, config)
        start = history_start if existing.empty else existing["timestamp"].max().date()
        if start > end:
            return
        bars = fetch_candles(row["instrument_key"], start, end, config)
        save_bars(symbol, bars, config)
    except Exception as exc:
        logger.error("%s: backfill failed: %s", symbol, exc)
        errors[symbol] = str(exc)


if __name__ == "__main__":
    cfg = load_config()
    setup_logging(cfg["logging"]["level"], resolve_path(cfg, "logs_dir") / "backfill.log")
    backfill_all(cfg)
