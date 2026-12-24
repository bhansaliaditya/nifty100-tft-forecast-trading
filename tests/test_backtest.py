import numpy as np
import pandas as pd
import pytest

from trading.eval.backtest import predictions_to_positions, run_backtest
from trading.eval.metrics import compute_metrics

BAR_TIMES = ["09:15", "10:15", "11:15", "12:15", "13:15", "14:15", "15:15"]


def _stamp(day, clock):
    return pd.Timestamp(f"{day} {clock}:00", tz="Asia/Kolkata")


def _session(symbols, day, prices):
    """One day of bars. `prices[(symbol, clock)]` is (open, close); missing names stay at 100."""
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


def test_equal_weight_book_is_the_five_highest_and_five_lowest(config):
    config["portfolio"]["cost_hurdle"] = False
    symbols = [f"S{i:02d}" for i in range(12)]
    scores = {symbol: float(index) for index, symbol in enumerate(symbols)}
    book = predictions_to_positions(_predict(symbols, "2024-01-02", "10:15", scores), config)

    assert set(book.loc[book["side"] == "long", "symbol"]) == {"S11", "S10", "S09", "S08", "S07"}
    assert set(book.loc[book["side"] == "short", "symbol"]) == {"S00", "S01", "S02", "S03", "S04"}
    assert book["weight"].abs().sum() == pytest.approx(1)
    assert book["weight"].abs().eq(0.1).all()
    assert book["symbol"].is_unique


def test_a_tie_keeps_longs_and_shorts_from_sharing_a_name(config):
    config["portfolio"]["cost_hurdle"] = False
    config["portfolio"]["n_long"] = 1
    config["portfolio"]["n_short"] = 1
    symbols = ["DDD", "CCC", "BBB", "AAA"]
    predictions = _predict(symbols, "2024-01-02", "10:15", {symbol: 0.0 for symbol in symbols})
    book = predictions_to_positions(predictions, config)
    assert book.loc[book["side"] == "long", "symbol"].item() == "AAA"
    assert book.loc[book["side"] == "short", "symbol"].item() == "BBB"


def test_a_short_list_shrinks_both_sides(config):
    config["portfolio"]["cost_hurdle"] = False
    symbols = [f"S{i}" for i in range(6)]
    predictions = _predict(symbols, "2024-01-02", "10:15", {symbol: float(index) for index, symbol in enumerate(symbols)})
    book = predictions_to_positions(predictions, config)
    assert (book["side"] == "long").sum() == 3
    assert (book["side"] == "short").sum() == 3
    assert set(book.loc[book["side"] == "long", "symbol"]).isdisjoint(book.loc[book["side"] == "short", "symbol"])


def test_volatility_sizing_gives_the_calmer_name_more_weight(config):
    config["portfolio"]["cost_hurdle"] = False
    config["portfolio"]["n_long"] = 2
    config["portfolio"]["n_short"] = 2
    config["portfolio"]["sizing"] = "volatility"
    predictions = _predict(["A", "B", "C", "D"], "2024-01-02", "10:15", {"A": 4, "B": 3, "C": 2, "D": 1})
    predictions["volatility"] = [1.0, 3.0, 2.0, 2.0]
    book = predictions_to_positions(predictions, config).set_index("symbol")
    assert book.loc["A", "weight"] == pytest.approx(0.375)
    assert book.loc["B", "weight"] == pytest.approx(0.125)
    assert book.loc["C", "weight"] == pytest.approx(-0.25)
    assert book.loc["D", "weight"] == pytest.approx(-0.25)
    assert book.loc[book["side"] == "long", "weight"].sum() == pytest.approx(0.5)
    assert book.loc[book["side"] == "short", "weight"].sum() == pytest.approx(-0.5)


def test_a_forecast_below_the_cutoff_stays_in_cash(config):
    assert config["portfolio"]["cost_hurdle_return"] == 0.005
    day = "2024-01-02"
    clears = _predict(["AAA", "BBB"], day, "10:15", {"AAA": 0.005, "BBB": -0.005})
    assert set(predictions_to_positions(clears, config)["symbol"]) == {"AAA", "BBB"}
    misses = _predict(["AAA", "BBB"], day, "10:15", {"AAA": 0.0049, "BBB": -0.005})
    assert predictions_to_positions(misses, config).empty
    symbols = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    # Two names clear the cutoff on each side. CCC and EEE do not, so they take no slot.
    scores = {"AAA": 0.01, "BBB": 0.008, "CCC": 0.0001, "DDD": -0.01, "EEE": -0.0001, "FFF": -0.009}
    book = predictions_to_positions(_predict(symbols, day, "10:15", scores), config)
    assert set(book["symbol"]) == {"AAA", "BBB", "DDD", "FFF"}
    assert book["weight"].abs().eq(0.1).all()
    assert book["weight"].abs().sum() == pytest.approx(0.4)

    only_longs = _predict(symbols, day, "11:15", {symbol: 0.01 for symbol in symbols})
    assert predictions_to_positions(only_longs, config).empty
    assert predictions_to_positions(only_longs, config, horizon="next_3h", model="tft").empty
    assert predictions_to_positions(only_longs, config, horizon="until_close", model="lightgbm").empty

    tft_longs = predictions_to_positions(only_longs, config, horizon="until_close", model="tft")
    assert set(tft_longs["symbol"]) == set(symbols[:5])
    assert set(tft_longs["side"]) == {"long"}
    assert tft_longs["weight"].eq(0.1).all()

    only_shorts = _predict(symbols, day, "12:15", {symbol: -0.01 for symbol in symbols})
    tft_shorts = predictions_to_positions(only_shorts, config, horizon="until_close", model="tft")
    assert set(tft_shorts["side"]) == {"short"}
    assert tft_shorts["weight"].eq(-0.1).all()

    bars = _session(symbols, day, {})
    trades = run_backtest(_predict(symbols, day, "10:15", scores), bars, "until_close", config)
    assert trades["notional"].sum() == pytest.approx(0.4 * config["portfolio"]["capital"] / 5)
    assert set(trades["symbol"]) == {"AAA", "BBB", "DDD", "FFF"}

    one_sided = run_backtest(only_longs, bars, "until_close", config, model="tft")
    assert set(one_sided["side"]) == {"long"}
    assert len(one_sided) == 5
    assert run_backtest(only_longs, bars, "until_close", config, model="lightgbm").empty
    assert run_backtest(only_longs, bars, "next_3h", config, model="tft").empty


def test_fills_use_the_next_bars_open_and_the_horizon_close(config):
    config["portfolio"]["n_long"] = 1
    config["portfolio"]["n_short"] = 1
    day = "2024-01-02"
    bars = _session(["AAA", "BBB"], day, {
        ("AAA", "10:15"): (50.0, 999.0),
        ("AAA", "11:15"): (100.0, 101.0),
        ("AAA", "15:15"): (104.0, 110.0),
        ("BBB", "11:15"): (100.0, 99.0),
        ("BBB", "15:15"): (96.0, 90.0),
    })
    predictions = _predict(["AAA", "BBB"], day, "10:15", {"AAA": 1.0, "BBB": -1.0})
    trades = run_backtest(predictions, bars, "until_close", config).set_index("symbol")

    assert trades.loc["AAA", "entry_time"] == _stamp(day, "11:15")
    assert trades.loc["AAA", "exit_time"] == _stamp(day, "15:15")
    assert trades.loc["AAA", "entry_price"] == 100
    assert trades.loc["AAA", "exit_price"] == 110
    assert trades.loc["AAA", "side"] == "long"
    assert trades.loc["AAA", "gross_pnl"] == pytest.approx(1_000)
    assert trades.loc["BBB", "side"] == "short"
    assert trades.loc["BBB", "gross_pnl"] == pytest.approx(1_000)
    assert trades["net_pnl"].sum() < trades["gross_pnl"].sum()
    assert (trades["entry_time"].dt.date == trades["exit_time"].dt.date).all()


def test_a_horizon_that_passes_the_close_is_skipped_and_until_close_exits_at_1515(config):
    config["portfolio"]["n_long"] = 1
    config["portfolio"]["n_short"] = 1
    day = "2024-01-02"
    bars = _session(["AAA", "BBB"], day, {
        ("AAA", "15:15"): (100.0, 105.0),
    })
    at_1315 = _predict(["AAA", "BBB"], day, "13:15", {"AAA": 1.0, "BBB": -1.0})
    at_1415 = _predict(["AAA", "BBB"], day, "14:15", {"AAA": 1.0, "BBB": -1.0})

    assert run_backtest(at_1315, bars, "next_3h", config).empty

    trades = run_backtest(at_1415, bars, "until_close", config)
    assert set(trades["exit_time"]) == {_stamp(day, "15:15")}
    assert set(trades["entry_time"]) == {_stamp(day, "15:15")}
    assert (trades["entry_time"].dt.date == trades["exit_time"].dt.date).all()


def test_overlapping_books_stay_inside_the_capital(config):
    config["portfolio"]["n_long"] = 1
    config["portfolio"]["n_short"] = 1
    day = "2024-01-02"
    bars = _session(["AAA", "BBB"], day, {})
    predictions = pd.concat([
        _predict(["AAA", "BBB"], day, clock, {"AAA": 1.0, "BBB": -1.0})
        for clock in ("10:15", "11:15", "12:15", "13:15")
    ], ignore_index=True)
    trades = run_backtest(predictions, bars, "next_3h", config)

    assert set(trades["timestamp"].dt.strftime("%H:%M")) == {"10:15", "11:15", "12:15"}
    per_decision = trades.groupby("timestamp")["notional"].sum()
    assert per_decision.to_numpy() == pytest.approx(config["portfolio"]["capital"] / 3)

    slot = _stamp(day, "13:15")
    open_now = trades[(trades["entry_time"] <= slot) & (trades["exit_time"] >= slot)]
    assert open_now["notional"].sum() == pytest.approx(config["portfolio"]["capital"])


def test_random_predictions_on_a_flat_market_lose_exactly_the_costs(config, bars_factory):
    config["portfolio"]["cost_hurdle"] = False
    days = pd.bdate_range("2024-01-02", periods=5).strftime("%Y-%m-%d").tolist()
    symbols = [f"S{i:02d}" for i in range(10)]
    bars = pd.concat([bars_factory(days).assign(symbol=symbol) for symbol in symbols], ignore_index=True)
    rng = np.random.default_rng(42)
    decisions = config["market"]["decision_times"]
    chosen = bars[bars["timestamp"].dt.strftime("%H:%M").isin(decisions)]
    predictions = chosen[["symbol", "timestamp"]].copy()
    predictions["prediction"] = rng.normal(size=len(predictions))
    actuals = predictions[["symbol", "timestamp"]].assign(actual=0.0)

    trades = run_backtest(predictions, bars, "until_close", config)
    metrics = compute_metrics(predictions, actuals, trades, config)

    assert metrics.gross_pnl == pytest.approx(0)
    assert metrics.pnl == pytest.approx(-metrics.costs)
    assert metrics.pnl < 0
    assert metrics.turnover == pytest.approx(2)
    assert metrics.max_drawdown == pytest.approx(metrics.pnl / config["portfolio"]["capital"])
    assert (trades["entry_time"].dt.date == trades["exit_time"].dt.date).all()


def test_random_predictions_on_a_noisy_market_lose_about_what_they_pay(config):
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2024-01-02", periods=40, tz="Asia/Kolkata")
    symbols = [f"S{i:02d}" for i in range(12)]
    rows = []
    for symbol in symbols:
        price = 100.0
        for day in days:
            for clock in BAR_TIMES:
                close = price * float(np.exp(rng.normal(0, 0.004)))
                rows.append({
                    "symbol": symbol,
                    "timestamp": day + pd.Timedelta(hours=int(clock[:2]), minutes=int(clock[3:])),
                    "open": price,
                    "close": close,
                })
                price = close
    bars = pd.DataFrame(rows)
    decisions = bars[bars["timestamp"].dt.strftime("%H:%M").isin(config["market"]["decision_times"])]
    predictions = decisions[["symbol", "timestamp"]].copy()
    predictions["prediction"] = rng.normal(size=len(predictions))

    trades = run_backtest(predictions, bars, "until_close", config)
    gross = trades["gross_pnl"].sum()
    costs = trades["cost"].sum()
    net = trades["net_pnl"].sum()
    assert net < 0
    assert abs(gross) < costs
    assert net == pytest.approx(gross - costs)
