"""End-of-day jobs: keep the new bars and compare live P&L with the backtest."""

from __future__ import annotations

import json
import logging
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from trading.alerts.telegram import send_alert
from trading.config import load_config, resolve_path
from trading.data.live_fetch import load_all_bars, top_up_history
from trading.eval.backtest import run_backtest
from trading.execution.live import LiveStore
from trading.execution.paper_broker import PaperBroker
from trading.models.champion import active_model_name
from trading.logging_setup import setup_logging

logger = logging.getLogger("trading.pipelines.daily")


def append_session(config: dict[str, Any], through=None) -> dict[str, str]:
    """Fetch any missing historical bars through `through` (yesterday by default)."""
    return top_up_history(config, through=through)


def compare_live_to_backtest(
    config: dict[str, Any],
    day: str | pd.Timestamp,
) -> dict[str, Any]:
    """Replay the day's stored signals through the backtester and compare P&L."""
    tz = ZoneInfo(config["project"]["timezone"])
    session = pd.Timestamp(day)
    if session.tzinfo is None:
        session = session.tz_localize(tz)
    else:
        session = session.tz_convert(tz)
    session = session.normalize()

    store = LiveStore(config)
    broker = PaperBroker(config)
    try:
        signals = store.signals(session)
        live_trades = broker.trades()
        if not live_trades.empty:
            live_stamps = pd.to_datetime(live_trades["timestamp"])
            live_trades = live_trades.loc[live_stamps.dt.normalize() == session]
        live_pnl = 0.0 if live_trades.empty else float(live_trades["net_pnl"].sum())

        bars = load_all_bars(config)
        stamps = pd.to_datetime(bars["timestamp"])
        day_bars = bars.loc[stamps.dt.normalize() == session]
        backtest_frames = []
        if not signals.empty and not day_bars.empty:
            for horizon, group in signals.groupby("horizon", sort=False):
                predicted = group.loc[:, ["symbol", "timestamp", "prediction"]]
                backtest_frames.append(
                    run_backtest(predicted, day_bars, str(horizon), config, model=active_model_name(config))
                )
        backtest_trades = (
            pd.concat(backtest_frames, ignore_index=True) if backtest_frames else pd.DataFrame()
        )
        backtest_pnl = 0.0 if backtest_trades.empty else float(backtest_trades["net_pnl"].sum())
        n_trades = 0 if live_trades.empty else int(len(live_trades))
        detail = {
            "session": session.date().isoformat(),
            "live_pnl": live_pnl,
            "backtest_pnl": backtest_pnl,
            "gap": live_pnl - backtest_pnl,
            "live_trades": n_trades,
            "backtest_trades": 0 if backtest_trades.empty else int(len(backtest_trades)),
            "signals": 0 if signals.empty else int(len(signals)),
        }
        store.save_daily(
            session.date().isoformat(),
            live_pnl,
            backtest_pnl,
            n_trades,
            json.dumps(detail),
        )
    finally:
        store.close()
        broker.close()

    reports = resolve_path(config, "reports_dir")
    reports.mkdir(parents=True, exist_ok=True)
    path = reports / f"live_vs_backtest_{session.date().isoformat()}.json"
    path.write_text(json.dumps(detail, indent=2))
    send_alert(
        config,
        f"{session.date()}: live {live_pnl:.2f} vs backtest {backtest_pnl:.2f} (gap {detail['gap']:.2f})",
    )
    logger.info("daily compare %s", detail)
    return detail


def run_daily(config: dict[str, Any], day: str | pd.Timestamp) -> dict[str, Any]:
    """Append bars, then compare that session's live book with the backtest."""
    errors = append_session(config)
    comparison = compare_live_to_backtest(config, day)
    comparison["fetch_errors"] = errors
    return comparison


def main() -> None:
    config = load_config()
    setup_logging(config["logging"]["level"], resolve_path(config, "logs_dir") / "daily.log")
    tz = ZoneInfo(config["project"]["timezone"])
    day = pd.Timestamp.now(tz).normalize()
    print(json.dumps(run_daily(config, day), default=str, indent=2))


if __name__ == "__main__":
    main()
