import pandas as pd

from trading.data.upstox import candles_to_frame
from trading.data.validate import trading_calendar, validate_bars

DAYS = ["2026-12-01", "2026-12-02", "2026-12-03"]


def test_clean_bars_are_ok(config, bars_factory):
    bars = bars_factory(DAYS)
    report = validate_bars(bars, "X", "stock", config, trading_calendar(bars))
    assert report["status"] == "ok"
    assert report["rows"] == 21
    assert report["trading_days"] == 3
    assert report["examples"] == ""


def test_empty_bars_fail(config, bars_factory):
    assert validate_bars(bars_factory([]), "X", "stock", config)["status"] == "fail"


def test_duplicate_timestamps_fail(config, bars_factory):
    bars = bars_factory(DAYS)
    bars = pd.concat([bars, bars.iloc[[0]]], ignore_index=True)
    report = validate_bars(bars, "X", "stock", config)
    assert report["status"] == "fail"
    assert report["duplicate_timestamps"] == 2


def test_single_ohlc_violation_is_a_warning(config, bars_factory):
    bars = bars_factory(DAYS)
    bars.loc[3, "high"] = bars.loc[3, "close"] - 5
    report = validate_bars(bars, "X", "stock", config)
    assert report["status"] == "warn"
    assert report["ohlc_violations"] == 1


def test_many_ohlc_violations_fail(config, bars_factory):
    bars = bars_factory(DAYS)
    limit = config["validation"]["max_ohlc_violations"]
    bars.loc[: limit, "high"] = bars.loc[: limit, "close"] - 5
    report = validate_bars(bars, "X", "stock", config)
    assert report["ohlc_violations"] == limit + 1
    assert report["status"] == "fail"


def test_nonpositive_price_fails(config, bars_factory):
    bars = bars_factory(DAYS)
    bars.loc[2, ["open", "low"]] = 0
    assert validate_bars(bars, "X", "stock", config)["nonpositive_prices"] == 1


def test_missing_bar_marks_incomplete_day(config, bars_factory):
    bars = bars_factory(DAYS).drop(index=4).reset_index(drop=True)
    report = validate_bars(bars, "X", "stock", config)
    assert report["status"] == "warn"
    assert report["incomplete_days"] == 1
    assert "2026-12-01 (6/7 bars)" in report["examples"]


def test_missing_and_extra_days_against_calendar(config, bars_factory):
    calendar = trading_calendar(bars_factory(DAYS))
    bars = bars_factory(["2026-12-01", "2026-12-03", "2026-12-04"])
    report = validate_bars(bars, "X", "stock", config, calendar)
    assert report["missing_days"] == 1
    assert report["extra_days"] == 1
    assert "2026-12-02" in report["examples"]


def test_days_outside_stock_history_are_not_missing(config, bars_factory):
    calendar = trading_calendar(bars_factory(["2026-11-30"] + DAYS))
    report = validate_bars(bars_factory(DAYS), "NEWLISTING", "stock", config, calendar)
    assert report["missing_days"] == 0


def test_zero_volume_only_checked_for_stocks(config, bars_factory):
    bars = bars_factory(DAYS, volume=0)
    assert validate_bars(bars, "X", "stock", config)["zero_volume_bars"] == 21
    index_report = validate_bars(bars, "NIFTY50", "index", config)
    assert index_report["zero_volume_bars"] == 0
    assert index_report["status"] == "ok"


def test_large_jump_flagged_with_percentage(config, bars_factory):
    bars = bars_factory(DAYS)
    after_split = bars["timestamp"].dt.date.astype(str) == "2026-12-03"
    bars.loc[after_split, ["open", "high", "low", "close"]] /= 2
    report = validate_bars(bars, "X", "stock", config)
    assert report["large_jumps"] == 1
    assert "2026-12-03 09:15:00+05:30 (-50.0%)" in report["examples"]


MUHURAT = [["2026-11-08T18:15:00+05:30", 100, 101, 99, 100, 10, 0]]


def with_muhurat(bars):
    return pd.concat([bars, candles_to_frame(MUHURAT)], ignore_index=True).sort_values("timestamp")


def test_without_calendar_special_sessions_are_flagged(config, bars_factory):
    report = validate_bars(with_muhurat(bars_factory(DAYS)), "NIFTY50", "index", config)
    assert report["off_schedule_bars"] == 1
    assert report["weekend_bars"] == 1
    assert report["incomplete_days"] == 1
    assert report["status"] == "warn"


def test_special_session_matching_reference_is_ok(config, bars_factory):
    calendar = trading_calendar(with_muhurat(bars_factory(DAYS)))
    report = validate_bars(with_muhurat(bars_factory(DAYS)), "X", "stock", config, calendar)
    assert report["status"] == "ok"


def test_stock_missing_bar_the_reference_has_is_incomplete(config, bars_factory):
    calendar = trading_calendar(bars_factory(DAYS))
    stock = bars_factory(DAYS).drop(index=10).reset_index(drop=True)
    report = validate_bars(stock, "X", "stock", config, calendar)
    assert report["incomplete_days"] == 1
    assert "2026-12-02 (6/7 bars)" in report["examples"]


def test_stock_bar_not_in_reference_is_off_schedule(config, bars_factory):
    calendar = trading_calendar(bars_factory(DAYS))
    stock = pd.concat([bars_factory(DAYS), bars_factory(["2026-12-02"], times=["09:45"])],
                      ignore_index=True).sort_values("timestamp")
    report = validate_bars(stock, "X", "stock", config, calendar)
    assert report["off_schedule_bars"] == 1
    assert report["incomplete_days"] == 0
