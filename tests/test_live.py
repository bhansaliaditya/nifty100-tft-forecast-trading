import json
from datetime import date

import pandas as pd
import pytest

from trading.data.live_fetch import fetch_live_bars
from trading.data.upstox import fetch_intraday_candles
from trading.data.yahoo import _chart_to_bars, yahoo_ticker
from trading.execution.live import LiveStore, bar_clock, run_hour, run_session
from trading.execution.paper_broker import PaperBroker
from trading.models.champion import live_series
from trading.pipelines.daily import compare_live_to_backtest
from trading.pipelines.weekly_retrain import promotion_decision, recent_window

BAR_TIMES = ["09:15", "10:15", "11:15", "12:15", "13:15", "14:15", "15:15"]
SYMBOLS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "III", "JJJ", "KKK", "LLL"]


def _stamp(day, clock):
    return pd.Timestamp(f"{day} {clock}:00", tz="Asia/Kolkata")


def _write_universe(config):
    rows = [
        {"symbol": "NIFTY50", "name": "Nifty", "industry": "Index", "isin": "", "instrument_key": "N", "kind": "index"},
        {"symbol": "INDIA_VIX", "name": "VIX", "industry": "Index", "isin": "", "instrument_key": "V", "kind": "index"},
    ]
    for symbol in SYMBOLS:
        rows.append({
            "symbol": symbol,
            "name": symbol,
            "industry": "Test",
            "isin": "",
            "instrument_key": symbol,
            "kind": "stock",
        })
    path = pd.DataFrame(rows)
    dest = pd.io.common.stringify_path(config["paths"]["data_dir"])
    from pathlib import Path
    Path(config["paths"]["data_dir"]).mkdir(parents=True, exist_ok=True)
    path.to_csv(Path(config["paths"]["data_dir"]) / "universe.csv", index=False)


def _write_session(config, day, skip_nifty=False):
    from trading.data.store import save_bars

    _write_universe(config)
    names = ["NIFTY50", "INDIA_VIX", *SYMBOLS]
    for index, symbol in enumerate(names):
        if skip_nifty and symbol == "NIFTY50":
            continue
        rows = []
        price = 100.0 + index
        for clock in BAR_TIMES:
            rows.append({
                "timestamp": _stamp(day, clock),
                "open": price,
                "high": price + 1,
                "low": price - 1,
                "close": price + 0.2,
                "volume": 1000,
                "oi": 0,
            })
            price += 0.1
        save_bars(symbol, pd.DataFrame(rows), config)


class FakePredictor:
    def predict_hour(self, dataset, stamp, horizon):
        rows = dataset.loc[pd.to_datetime(dataset["timestamp"]) == stamp]
        if rows.empty:
            rows = pd.DataFrame({"symbol": SYMBOLS, "timestamp": stamp})
        scores = []
        for i, symbol in enumerate(SYMBOLS):
            scores.append(0.02 if i < 5 else (-0.02 if i >= len(SYMBOLS) - 5 else 0.0))
        return pd.DataFrame({
            "symbol": SYMBOLS,
            "timestamp": stamp,
            "prediction": scores,
        })


def test_intraday_url_uses_the_live_endpoint(config):
    from test_upstox import FakeSession, ok

    session = FakeSession([ok([])])
    fetch_intraday_candles("NSE_EQ|INE002A01018", config, session)
    assert session.urls[0] == (
        "https://api.upstox.com/v3/historical-candle/intraday/NSE_EQ%7CINE002A01018/hours/1"
    )


def test_yahoo_keeps_session_clocks(config):
    payload = {
        "chart": {
            "result": [{
                "timestamp": [int(_stamp("2026-12-23", "10:15").timestamp()), int(_stamp("2026-12-23", "10:45").timestamp())],
                "indicators": {"quote": [{
                    "open": [100.0, 101.0],
                    "high": [101.0, 102.0],
                    "low": [99.0, 100.0],
                    "close": [100.5, 101.5],
                    "volume": [10, 11],
                }]},
            }]
        }
    }
    bars = _chart_to_bars(payload, pd.Timestamp("2026-12-23", tz="Asia/Kolkata").tz, config["market"]["bar_times"])
    assert list(bars["timestamp"].dt.strftime("%H:%M")) == ["10:15"]
    assert yahoo_ticker("RELIANCE") == "RELIANCE.NS"
    assert yahoo_ticker("NIFTY50") == "^NSEI"


def test_upstox_failure_falls_back_to_yahoo(config, monkeypatch):
    _write_universe(config)
    config["eligibility"]["min_history_months"] = 0

    from trading.data.upstox import UpstoxError

    def boom(*_args, **_kwargs):
        raise UpstoxError("upstox down")

    def fake_yahoo(symbol, start, end, _config, session=None):
        return pd.DataFrame({
            "timestamp": [_stamp("2026-12-23", "10:15")],
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.5],
            "volume": [10],
            "oi": [0],
        })

    monkeypatch.setattr("trading.data.live_fetch.fetch_candles", boom)
    monkeypatch.setattr("trading.data.live_fetch.fetch_intraday_candles", boom)
    monkeypatch.setattr("trading.data.live_fetch.fetch_yahoo_bars", fake_yahoo)
    monkeypatch.setattr("trading.data.live_fetch.top_up_history", lambda *_args, **_kwargs: {})
    bars, errors = fetch_live_bars(config, _stamp("2026-12-23", "10:15"), max_workers=1)
    assert errors == {}
    assert set(bars["symbol"]) >= {"NIFTY50", "AAA"}


def test_holiday_is_skipped(config):
    config["eligibility"]["min_history_months"] = 0
    _write_session(config, "2026-12-23", skip_nifty=True)
    result = run_hour(config, _stamp("2026-12-23", "10:15"), predictor=FakePredictor(), fetch=False)
    assert result["status"] == "skipped"


def test_run_hour_is_safe_to_call_twice(config):
    config["eligibility"]["min_history_months"] = 0
    config["portfolio"]["n_long"] = 1
    config["portfolio"]["n_short"] = 1
    _write_session(config, "2026-12-23")
    first = run_hour(config, _stamp("2026-12-23", "10:15"), predictor=FakePredictor(), fetch=False)
    second = run_hour(config, _stamp("2026-12-23", "10:15"), predictor=FakePredictor(), fetch=False)
    assert first["status"] == "done"
    assert second["status"] == "done"
    broker = PaperBroker(config)
    try:
        orders = broker.orders()
    finally:
        broker.close()
    entries = orders.loc[orders["intent"] == "entry"] if not orders.empty else orders
    assert entries["decision_time"].nunique() <= 2


def test_full_session_matches_itself_on_replay(config):
    config["eligibility"]["min_history_months"] = 0
    config["portfolio"]["n_long"] = 1
    config["portfolio"]["n_short"] = 1
    _write_session(config, "2026-12-23")
    results = run_session(config, "2026-12-23", predictor=FakePredictor(), fetch=False)
    assert [row["status"] for row in results] == ["done"] * 7
    broker = PaperBroker(config)
    try:
        trades = broker.trades()
        pnl = broker.realized_pnl()
    finally:
        broker.close()
    assert not trades.empty
    comparison = compare_live_to_backtest(config, "2026-12-23")
    assert comparison["live_pnl"] == pytest.approx(comparison["backtest_pnl"])
    assert comparison["gap"] == pytest.approx(0.0)
    again = run_session(config, "2026-12-23", predictor=FakePredictor(), fetch=False)
    assert [row["status"] for row in again] == ["done"] * 7
    broker = PaperBroker(config)
    try:
        assert broker.realized_pnl() == pytest.approx(pnl)
        assert len(broker.trades()) == len(trades)
    finally:
        broker.close()


def test_bar_clock_snaps_to_the_closed_hour(config):
    stamp = bar_clock(config, "2026-12-23 10:17:00+05:30")
    assert stamp == _stamp("2026-12-23", "10:15")


def test_live_series_keeps_the_unfinished_bar(config):
    config["sequence"]["lookback"] = 8
    rows = []
    days = pd.bdate_range("2024-01-02", periods=10, tz="Asia/Kolkata")
    for day in days:
        row = {
            "symbol": "AAA",
            "timestamp": day + pd.Timedelta(hours=10, minutes=15),
            "is_decision": True,
            "eligible": True,
            "target_until_close": 0.01,
        }
        for name in __import__("trading.features.features", fromlist=["feature_columns"]).feature_columns(config):
            row[name] = 0.1
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.loc[frame.index[-1], "target_until_close"] = pd.NA
    history = live_series(frame, config, "until_close", frame["timestamp"].iloc[-1])
    assert not history.empty
    assert history["real_timestamp"].max() == frame["timestamp"].iloc[-1]
    assert history["y"].iloc[-1] == 0.0


def test_promotion_requires_the_margin():
    promoted, reason = promotion_decision(10.0, 10.5, 1.0)
    assert promoted is False
    assert "did not beat" in reason
    promoted, reason = promotion_decision(10.0, 12.0, 1.0)
    assert promoted is True
    assert "beat champion" in reason


def test_recent_window_uses_the_last_sessions(config):
    days = pd.bdate_range("2024-01-02", periods=40, tz="Asia/Kolkata")
    rows = []
    for day in days:
        rows.append({"symbol": "NIFTY50", "timestamp": day + pd.Timedelta(hours=10, minutes=15)})
        rows.append({"symbol": "AAA", "timestamp": day + pd.Timedelta(hours=10, minutes=15)})
    fold = recent_window(pd.DataFrame(rows), config, sessions=5)
    assert fold.test_end > fold.test_start
    assert fold.train_end <= fold.test_start
