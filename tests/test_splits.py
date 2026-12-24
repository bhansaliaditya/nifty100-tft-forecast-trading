import pandas as pd
import pytest

from trading.eval.splits import training_row_mask, walk_forward_splits


def bars_for(symbols, start="2022-01-03", end="2026-12-07"):
    """One bar per business day, at 15:15 IST, for each symbol."""
    days = pd.bdate_range(start, end, tz="Asia/Kolkata")
    frames = []
    for symbol, first in symbols.items():
        own = days[days >= pd.Timestamp(first, tz="Asia/Kolkata")]
        frames.append(pd.DataFrame({
            "symbol": symbol,
            "timestamp": own + pd.Timedelta(hours=15, minutes=15),
        }))
    return pd.concat(frames, ignore_index=True)


def test_folds_leave_an_embargo_gap_and_stop_before_the_lockbox(config):
    config["evaluation"]["train_months"] = 12
    bars = bars_for({"NIFTY50": "2022-01-03", "AAA": "2022-01-03", "BBB": "2022-01-03"})
    result = walk_forward_splits(bars, config)

    assert result.lockbox_start == pd.Timestamp("2026-10-01", tz="Asia/Kolkata")
    assert result.folds
    days = pd.DatetimeIndex(sorted(bars.loc[bars.symbol == "NIFTY50", "timestamp"].dt.normalize().unique()))
    for fold in result.folds:
        train_days = days[(days >= fold.train_start) & (days < fold.train_end)]
        test_days = days[(days >= fold.test_start) & (days < fold.test_end)]
        gap = days[(days >= fold.train_end) & (days < fold.test_start)]
        assert len(gap) >= config["evaluation"]["embargo_trading_days"]
        assert set(train_days).isdisjoint(test_days)
        assert set(train_days).isdisjoint(gap)
        assert test_days.max() < result.lockbox_start
        assert train_days.max() < result.lockbox_start
        assert fold.test_end - fold.test_start < pd.Timedelta(days=32)


def test_windows_roll_instead_of_growing(config):
    bars = bars_for({"NIFTY50": "2022-01-03", "AAA": "2022-01-03"})
    folds = walk_forward_splits(bars, config).folds
    first, last = folds[0], folds[-1]
    assert first.test_start == pd.Timestamp("2023-02-01", tz="Asia/Kolkata")
    assert last.test_start == pd.Timestamp("2026-09-01", tz="Asia/Kolkata")
    assert last.train_start > first.train_start
    assert abs((first.train_end - first.train_start) - (last.train_end - last.train_start)) < pd.Timedelta(days=5)


def test_symbol_joins_only_after_twelve_months(config):
    bars = bars_for({
        "NIFTY50": "2022-01-03",
        "OLD": "2022-01-03",
        "NEW": "2024-06-03",
    })
    folds = {fold.test_start: fold.symbols for fold in walk_forward_splits(bars, config).folds}
    june_2025 = pd.Timestamp("2025-06-02", tz="Asia/Kolkata")
    july_2025 = pd.Timestamp("2025-07-01", tz="Asia/Kolkata")
    # June 2025 starts before NEW has 12 months (first bar 2024-06-03).
    early = next(symbols for start, symbols in folds.items() if start == june_2025)
    later = next(symbols for start, symbols in folds.items() if start == july_2025)
    assert "NEW" not in early
    assert "OLD" in early
    assert "NEW" in later
    assert "NIFTY50" not in later


def test_purge_removes_a_label_that_reaches_the_test(config):
    bars = bars_for({"NIFTY50": "2022-01-03", "AAA": "2022-01-03"})
    fold = walk_forward_splits(bars, config).folds[0]
    # A bar inside the training window whose label is defined to end after the test starts.
    inside = fold.train_end - pd.Timedelta(days=2)
    rows = pd.DataFrame({
        "timestamp": [inside, inside],
        "label_end": [inside, fold.test_start + pd.Timedelta(hours=1)],
    })
    mask = training_row_mask(rows["timestamp"], fold, config, rows["label_end"])
    assert mask.tolist() == [True, False]


def test_same_day_labels_survive_the_embargo(config):
    bars = bars_for({"NIFTY50": "2022-01-03", "AAA": "2022-01-03"})
    fold = walk_forward_splits(bars, config).folds[0]
    last_train_bar = fold.train_end - pd.Timedelta(hours=9)
    mask = training_row_mask(pd.Series([last_train_bar]), fold, config)
    assert bool(mask.iloc[0])


def test_missing_train_months_raises(config):
    config["evaluation"]["train_months"] = None
    bars = bars_for({"NIFTY50": "2022-01-03"})
    with pytest.raises(Exception, match="train_months"):
        walk_forward_splits(bars, config)
