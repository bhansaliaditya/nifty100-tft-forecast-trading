import numpy as np
import pandas as pd

from trading.data.upstox import candles_to_frame
from trading.features.targets import make_targets

TIMES = ["09:15", "10:15", "11:15", "12:15", "13:15", "14:15", "15:15"]
# open and close climb by 1 each bar: 09:15 is 100/101, 15:15 is 106/107
PRICES = [(100 + i, 101 + i) for i in range(len(TIMES))]


def one_day(day="2024-06-03", symbol="AAA"):
    candles = [
        [f"{day}T{t}:00+05:30", op, op + 1, op - 1, cl, 1000, 0]
        for t, (op, cl) in zip(TIMES, PRICES)
    ]
    bars = candles_to_frame(candles)
    bars["symbol"] = symbol
    return bars


def targets_at(config, time, day="2024-06-03"):
    result = make_targets(one_day(day), config["targets"]["horizons"], config)
    row = result[result["timestamp"].dt.strftime("%H:%M") == time].iloc[0]
    return row


def test_targets_from_the_next_bars_open(config):
    skipped = targets_at(config, "10:15")
    assert pd.isna(skipped["target_until_close"])
    row = targets_at(config, "11:15")
    # entry is the 12:15 open (103); until close exits at the 15:15 close
    assert row["target_until_close"] == np.log(107 / 103)


def test_later_decision_until_close_still_exits_at_1515(config):
    row = targets_at(config, "13:15")
    assert row["target_until_close"] == np.log(107 / 105)


def test_last_decision_until_close_is_the_closing_bar(config):
    row = targets_at(config, "14:15")
    assert row["target_until_close"] == np.log(107 / 106)


def test_opening_bar_is_not_a_decision(config):
    row = targets_at(config, "09:15")
    assert pd.isna(row["target_until_close"])


def test_targets_do_not_cross_into_the_next_day(config):
    days = pd.concat([one_day("2024-06-03"), one_day("2024-06-04")], ignore_index=True)
    result = make_targets(days, config["targets"]["horizons"], config)
    first = result[result["timestamp"].dt.date.astype(str) == "2024-06-03"]
    at_1415 = first[first["timestamp"].dt.strftime("%H:%M") == "14:15"].iloc[0]
    assert at_1415["target_until_close"] == np.log(107 / 106)


def test_missing_exit_bar_leaves_the_target_empty(config):
    day = one_day()
    day = day[day["timestamp"].dt.strftime("%H:%M") != "15:15"]
    result = make_targets(day, config["targets"]["horizons"], config)
    assert result["target_until_close"].isna().all()


def test_muhurat_bar_has_no_target(config):
    day = one_day()
    muhurat = candles_to_frame([["2024-11-01T18:15:00+05:30", 100, 101, 99, 100, 10, 0]])
    muhurat["symbol"] = "AAA"
    result = make_targets(pd.concat([day, muhurat], ignore_index=True), config["targets"]["horizons"], config)
    row = result[result["timestamp"].dt.strftime("%H:%M") == "18:15"].iloc[0]
    assert pd.isna(row["target_until_close"])
