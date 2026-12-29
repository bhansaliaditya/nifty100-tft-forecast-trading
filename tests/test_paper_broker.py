import pandas as pd
import pytest

from trading.eval.backtest import run_backtest
from trading.execution.paper_broker import PaperBroker, replay_day

BAR_TIMES = ["09:15", "10:15", "11:15", "12:15", "13:15", "14:15", "15:15"]


def _stamp(day, clock):
    return pd.Timestamp(f"{day} {clock}:00", tz="Asia/Kolkata")


def _session(symbols, day, prices):
    rows = []
    for symbol in symbols:
        for clock in BAR_TIMES:
            open_, close = prices.get((symbol, clock), (100.0, 100.0))
            rows.append({
                "symbol": symbol,
                "timestamp": _stamp(day, clock),
                "open": open_,
                "close": close,
            })
    return pd.DataFrame(rows)


def _predict(symbols, day, clock, scores):
    return pd.DataFrame({
        "symbol": list(symbols),
        "timestamp": _stamp(day, clock),
        "prediction": [scores[symbol] for symbol in symbols],
    })


def _same_trades(left, right):
    keys = ["symbol", "timestamp", "horizon"]
    left = left.sort_values(keys).reset_index(drop=True)
    right = right.sort_values(keys).reset_index(drop=True)
    assert list(left.columns) == list(right.columns)
    assert len(left) == len(right)
    for column in left.columns:
        if column in {"entry_price", "exit_price", "quantity", "notional", "gross_pnl", "slippage", "cost", "net_pnl", "weight"}:
            assert left[column].to_numpy() == pytest.approx(right[column].to_numpy())
        else:
            assert left[column].tolist() == right[column].tolist()


def _write_champion(config, model="tft"):
    from pathlib import Path
    import json

    folder = Path(config["paths"]["models_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "champion_v1.json").write_text(json.dumps({"model": model, "version": "champion_v1"}))


def test_replay_matches_the_backtester_on_one_day(config):
    config["portfolio"]["n_long"] = 1
    config["portfolio"]["n_short"] = 1
    day = "2024-01-02"
    bars = _session(["AAA", "BBB"], day, {
        ("AAA", "11:15"): (100.0, 101.0),
        ("AAA", "15:15"): (104.0, 110.0),
        ("BBB", "11:15"): (100.0, 99.0),
        ("BBB", "15:15"): (96.0, 90.0),
    })
    predictions = pd.concat([
        _predict(["AAA", "BBB"], day, clock, {"AAA": 1.0, "BBB": -1.0})
        for clock in config["market"]["decision_times"]
    ], ignore_index=True)

    paper = replay_day(predictions, bars, "until_close", config)
    backtest = run_backtest(predictions, bars, "until_close", config)
    _same_trades(paper, backtest)
    assert paper["net_pnl"].sum() == pytest.approx(backtest["net_pnl"].sum())
    assert paper["net_pnl"].sum() != 0


def test_tft_until_close_replay_can_trade_one_side(config):
    config["portfolio"]["n_long"] = 1
    config["portfolio"]["n_short"] = 1
    _write_champion(config, "tft")
    day = "2024-01-02"
    bars = _session(["AAA", "BBB"], day, {
        ("AAA", "11:15"): (100.0, 101.0),
        ("AAA", "15:15"): (104.0, 110.0),
        ("BBB", "11:15"): (100.0, 100.0),
        ("BBB", "15:15"): (100.0, 100.0),
    })
    predictions = _predict(["AAA", "BBB"], day, "10:15", {"AAA": 0.01, "BBB": 0.002})
    paper = replay_day(predictions, bars, "until_close", config)
    backtest = run_backtest(predictions, bars, "until_close", config, model="tft")
    _same_trades(paper, backtest)
    assert list(paper["symbol"]) == ["AAA"]
    assert list(paper["side"]) == ["long"]


def test_until_close_replay_keeps_the_late_hours_and_matches_the_backtester(config):
    config["portfolio"]["n_long"] = 1
    config["portfolio"]["n_short"] = 1
    day = "2024-01-02"
    bars = _session(["AAA", "BBB"], day, {
        ("AAA", "13:15"): (100.0, 108.0),
        ("BBB", "13:15"): (100.0, 92.0),
    })
    predictions = pd.concat([
        _predict(["AAA", "BBB"], day, clock, {"AAA": 1.0, "BBB": -1.0})
        for clock in ("10:15", "11:15", "12:15", "13:15", "14:15")
    ], ignore_index=True)

    paper = replay_day(predictions, bars, "until_close", config)
    backtest = run_backtest(predictions, bars, "until_close", config)
    _same_trades(paper, backtest)
    assert set(paper["timestamp"].dt.strftime("%H:%M")) == {"10:15", "11:15", "12:15", "13:15", "14:15"}


def test_state_survives_a_restart_and_a_repeated_hour_does_not_double_fill(config):
    config["portfolio"]["n_long"] = 1
    config["portfolio"]["n_short"] = 1
    day = "2024-01-02"
    bars = _session(["AAA", "BBB"], day, {
        ("AAA", "15:15"): (100.0, 110.0),
        ("BBB", "15:15"): (100.0, 90.0),
    })
    morning = _predict(["AAA", "BBB"], day, "10:15", {"AAA": 1.0, "BBB": -1.0})
    path = config["paths"]["db_path"]

    broker = PaperBroker(config, path)
    for clock in ("09:15", "10:15"):
        broker.on_bar(bars[bars["timestamp"] == _stamp(day, clock)])
    broker.submit(morning, "until_close")
    broker.submit(morning, "until_close")
    broker.close()

    resumed = PaperBroker(config, path)
    for clock in ("11:15", "12:15", "13:15", "14:15", "15:15"):
        resumed.on_bar(bars[bars["timestamp"] == _stamp(day, clock)])
    trades = resumed.trades()
    resumed.close()

    expected = run_backtest(morning, bars, "until_close", config)
    _same_trades(trades, expected)
    assert len(trades) == 2


def test_square_off_closes_an_open_position_at_1515(config):
    config["portfolio"]["n_long"] = 1
    config["portfolio"]["n_short"] = 1
    day = "2024-01-02"
    bars = _session(["AAA", "BBB"], day, {
        ("AAA", "15:15"): (100.0, 105.0),
        ("BBB", "15:15"): (100.0, 95.0),
    })
    broker = PaperBroker(config)
    morning = _predict(["AAA", "BBB"], day, "10:15", {"AAA": 1.0, "BBB": -1.0})
    for clock in BAR_TIMES:
        broker.on_bar(bars[bars["timestamp"] == _stamp(day, clock)])
        if clock == "10:15":
            broker.submit(morning, "until_close")
    assert set(broker.positions()["status"]) == {"closed"}
    assert broker.positions()["exit_time"].map(pd.Timestamp).eq(_stamp(day, "15:15")).all()
    broker.close()


def test_costs_and_slippage_are_recorded_on_both_fills(config):
    config["portfolio"]["n_long"] = 1
    config["portfolio"]["n_short"] = 1
    day = "2024-01-02"
    bars = _session(["AAA", "BBB"], day, {})
    predictions = _predict(["AAA", "BBB"], day, "10:15", {"AAA": 1.0, "BBB": -1.0})
    trades = replay_day(predictions, bars, "until_close", config)
    fills = None
    broker = PaperBroker(config)
    try:
        # replay_day used the config db; reopen and inspect the fills it stored
        fills = broker.fills()
    finally:
        broker.close()
    assert (trades["cost"] > 0).all()
    assert (trades["slippage"] > 0).all()
    assert trades["net_pnl"].sum() == pytest.approx(trades["gross_pnl"].sum() - trades["cost"].sum())
    assert len(fills) == 4
    assert set(fills["intent"]) == {"entry", "exit"}
