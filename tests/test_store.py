import pytest

from trading.data.store import bars_path, load_bars, save_bars


def test_load_missing_symbol_returns_empty(config):
    assert load_bars("NOPE", config).empty


def test_save_and_load_round_trip_keeps_timezone(config, bars_factory):
    bars = bars_factory(["2026-12-01", "2026-12-02"])
    save_bars("RELIANCE", bars, config)
    loaded = load_bars("RELIANCE", config)
    assert len(loaded) == 14
    assert str(loaded["timestamp"].dt.tz) == "Asia/Kolkata"
    assert loaded.equals(bars)


def test_saving_twice_creates_no_duplicates(config, bars_factory):
    bars = bars_factory(["2026-12-01"])
    save_bars("X", bars, config)
    save_bars("X", bars, config)
    assert len(load_bars("X", config)) == 7


def test_append_merges_and_sorts(config, bars_factory):
    save_bars("X", bars_factory(["2026-12-03"]), config)
    save_bars("X", bars_factory(["2026-12-01", "2026-12-02"]), config)
    loaded = load_bars("X", config)
    assert len(loaded) == 21
    assert loaded["timestamp"].is_monotonic_increasing


def test_newer_download_replaces_same_timestamp(config, bars_factory):
    save_bars("X", bars_factory(["2026-12-01"], price=100.0), config)
    save_bars("X", bars_factory(["2026-12-01"], price=105.0), config)
    assert (load_bars("X", config)["close"] == 105.0).all()


def test_saving_empty_does_not_create_file(config, bars_factory):
    save_bars("X", bars_factory([]), config)
    assert not bars_path("X", config).exists()


def test_no_temp_file_left_behind(config, bars_factory):
    save_bars("X", bars_factory(["2026-12-01"]), config)
    assert [p.name for p in bars_path("X", config).parent.iterdir()] == ["X.parquet"]


def test_missing_columns_rejected(config, bars_factory):
    with pytest.raises(ValueError, match="missing columns"):
        save_bars("X", bars_factory(["2026-12-01"]).drop(columns=["volume"]), config)
