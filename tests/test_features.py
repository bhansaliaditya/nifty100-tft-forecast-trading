import numpy as np
import pandas as pd

from trading.data.upstox import candles_to_frame
from trading.features.features import cross_sectional_rank, make_features

BAR_TIMES = ["09:15", "10:15", "11:15", "12:15", "13:15", "14:15", "15:15"]


def make_bars(days, times=BAR_TIMES, price=100.0, volume=1000):
    candles = [
        [f"{day}T{clock}:00+05:30", price, price + 1, price - 1, price, volume, 0]
        for day in days
        for clock in times
    ]
    return candles_to_frame(candles)

DAYS = ["2024-06-03", "2024-06-04", "2024-06-05"]


def stocks(days=DAYS, symbols=("AAA", "BBB"), price=100.0, volume=1000):
    frames = []
    for i, symbol in enumerate(symbols):
        bars = make_bars(days, price=price + i * 10, volume=volume)
        bars["symbol"] = symbol
        frames.append(bars)
    return pd.concat(frames, ignore_index=True)


def market(bars, price=100.0, vix=15.0):
    times = bars.loc[bars["symbol"] == bars["symbol"].iloc[0], "timestamp"]
    rows = []
    for symbol, level in (("NIFTY50", price), ("INDIA_VIX", vix)):
        part = make_bars(sorted(times.dt.strftime("%Y-%m-%d").unique()), price=level)
        part["symbol"] = symbol
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def at(frame, symbol, day, time):
    stamp = pd.Timestamp(f"{day}T{time}:00+05:30")
    row = frame[(frame["symbol"] == symbol) & (frame["timestamp"] == stamp)]
    return row.iloc[0]


def test_overnight_gap_is_separate_from_the_bars_return(config):
    bars = stocks(symbols=("AAA",))
    morning = (bars["symbol"] == "AAA") & (bars["timestamp"] == pd.Timestamp("2024-06-04T09:15:00+05:30"))
    bars.loc[morning, "open"] = 110
    features = make_features(bars, market(bars), config, {"AAA": "Banks"})
    assert at(features, "AAA", "2024-06-04", "10:15")["overnight_gap"] == np.log(110 / 100)
    # the 09:15 open-to-close uses that bar's own open and close, not the previous close
    assert at(features, "AAA", "2024-06-04", "09:15")["oc_0"] == np.log(100 / 110)


def test_overnight_gap_is_known_before_the_session_closes(config):
    bars = stocks(days=DAYS[:2], symbols=("AAA",))
    morning = (bars["symbol"] == "AAA") & (bars["timestamp"] == pd.Timestamp("2024-06-04T09:15:00+05:30"))
    bars.loc[morning, "open"] = 110
    live = bars.loc[bars["timestamp"] <= pd.Timestamp("2024-06-04T10:15:00+05:30")]
    features = make_features(live, market(live), config, {"AAA": "Banks"})
    assert at(features, "AAA", "2024-06-04", "10:15")["overnight_gap"] == np.log(110 / 100)


def test_session_return_uses_the_days_open(config):
    bars = stocks(symbols=("AAA",))
    bars.loc[bars["timestamp"] == pd.Timestamp("2024-06-04T09:15:00+05:30"), "open"] = 110
    features = make_features(bars, market(bars), config, {"AAA": "Banks"})
    assert at(features, "AAA", "2024-06-04", "10:15")["session_return"] == np.log(100 / 110)


def test_volume_surprise_ignores_the_current_bar(config):
    config["features"]["volume_min_periods"] = 1
    bars = stocks(days=DAYS[:2], symbols=("AAA",))
    bars.loc[bars["timestamp"] == pd.Timestamp("2024-06-04T10:15:00+05:30"), "volume"] = 5000
    features = make_features(bars, market(bars), config, {"AAA": "Banks"})
    assert at(features, "AAA", "2024-06-04", "10:15")["volume_surprise"] == 5
    assert np.isnan(at(features, "AAA", "2024-06-03", "10:15")["volume_surprise"])


def test_industry_return_excludes_the_stock_itself(config):
    bars = stocks()
    # AAA close 110 (price 100 -> open 100), BBB stays flat at open 110 close 110
    aaa_open = bars.loc[bars["symbol"] == "AAA", "open"]
    bars.loc[bars["symbol"] == "AAA", "close"] = aaa_open * 1.1
    features = make_features(bars, market(bars), config, {"AAA": "Banks", "BBB": "Banks"})
    assert at(features, "AAA", "2024-06-03", "10:15")["industry_oc"] == 0
    assert at(features, "BBB", "2024-06-03", "10:15")["industry_oc"] == np.log(1.1)


def test_excess_return_subtracts_nifty(config):
    bars = stocks(symbols=("AAA",))
    own_open = bars["open"].copy()
    bars["close"] = own_open * 1.02
    mkt = market(bars)
    nifty = mkt["symbol"] == "NIFTY50"
    mkt.loc[nifty, "close"] = mkt.loc[nifty, "open"] * 1.01
    features = make_features(bars, mkt, config, {"AAA": "Banks"})
    row = at(features, "AAA", "2024-06-03", "10:15")
    assert row["nifty_oc"] == np.log(1.01)
    assert row["excess_oc"] == np.log(1.02) - np.log(1.01)


def test_demerger_gap_and_straddling_lookback_are_removed(config):
    config["features"]["vol_windows"] = [7]
    config["corporate_actions"]["demergers"] = [{"symbol": "AAA", "date": "2024-06-04"}]
    bars = stocks(symbols=("AAA", "BBB"))
    features = make_features(bars, market(bars), config, {"AAA": "Banks", "BBB": "IT"})
    assert np.isnan(at(features, "AAA", "2024-06-04", "09:15")["overnight_gap"])
    assert at(features, "BBB", "2024-06-04", "09:15")["overnight_gap"] == 0
    assert np.isnan(at(features, "AAA", "2024-06-04", "09:15")["oc_1"])
    assert at(features, "AAA", "2024-06-04", "10:15")["oc_1"] == 0
    assert np.isnan(at(features, "AAA", "2024-06-04", "09:15")["vol_7"])
    # by the 7th bar the window is entirely after the jump
    assert at(features, "AAA", "2024-06-04", "15:15")["vol_7"] == 0
    # the bar's own open-to-close is a real intraday move and stays
    assert at(features, "AAA", "2024-06-04", "09:15")["oc_0"] == 0


def test_stock_becomes_eligible_after_twelve_months(config):
    bars = stocks(days=["2022-01-03", "2023-01-03"], symbols=("AAA",))
    features = make_features(bars, market(bars), config, {"AAA": "Banks"})
    assert not at(features, "AAA", "2022-01-03", "10:15")["eligible"]
    assert at(features, "AAA", "2023-01-03", "10:15")["eligible"]


def test_muhurat_bar_is_not_a_decision(config):
    bars = stocks(days=["2024-11-01"], symbols=("AAA",))
    extra = make_bars(["2024-11-01"], times=["18:15"])
    extra["symbol"] = "AAA"
    bars = pd.concat([bars, extra], ignore_index=True)
    features = make_features(bars, market(bars), config, {"AAA": "Banks"})
    row = at(features, "AAA", "2024-11-01", "18:15")
    assert not row["is_decision"]
    assert row["minute_of_day"] == 18 * 60 + 15
    assert not at(features, "AAA", "2024-11-01", "10:15")["is_decision"]
    assert at(features, "AAA", "2024-11-01", "11:15")["is_decision"]


def test_rank_uses_only_eligible_stocks():
    stamp = pd.Timestamp("2024-06-03T10:15:00+05:30")
    frame = pd.DataFrame({
        "timestamp": [stamp, stamp, stamp],
        "oc_0": [1.0, 3.0, 2.0],
        "eligible": [True, True, False],
    })
    ranked = cross_sectional_rank(frame, ["oc_0"], eligible_only=True)
    assert ranked.loc[0, "oc_0_rank"] == 0.5
    assert ranked.loc[1, "oc_0_rank"] == 1.0
    assert np.isnan(ranked.loc[2, "oc_0_rank"])


def test_shuffling_future_bars_does_not_change_features(config):
    days = pd.bdate_range("2024-01-01", periods=20).strftime("%Y-%m-%d").tolist()
    bars = stocks(days=days, symbols=("AAA", "BBB", "CCC"))
    mkt = market(bars)
    industry = {"AAA": "Banks", "BBB": "Banks", "CCC": "IT"}
    config["corporate_actions"]["demergers"] = []
    base = make_features(bars, mkt, config, industry)

    cutoff = pd.Timestamp(f"{days[14]}T15:15:00+05:30")
    changed = bars.copy()
    future = changed["timestamp"] > cutoff
    changed.loc[future, "close"] *= 1.5
    changed.loc[future, "open"] *= 0.8
    changed.loc[future, "volume"] *= 4
    changed_market = mkt.copy()
    market_future = changed_market["timestamp"] > cutoff
    changed_market.loc[market_future, "close"] *= 1.5
    changed_market.loc[market_future, "open"] *= 0.8
    altered = make_features(changed, changed_market, config, industry)

    past = base["timestamp"] <= cutoff
    pd.testing.assert_frame_equal(
        base.loc[past].reset_index(drop=True),
        altered.loc[past].reset_index(drop=True),
    )
    assert base.loc[past, "vol_14"].notna().any()
    assert not np.allclose(
        base.loc[~past, "oc_0"].to_numpy(),
        altered.loc[~past, "oc_0"].to_numpy(),
        equal_nan=True,
    )
