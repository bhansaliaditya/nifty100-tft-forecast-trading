import pytest

from trading.config import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    REQUIRED_SECTIONS,
    ConfigError,
    load_config,
    resolve_path,
)


def test_default_config_loads_with_all_sections():
    config = load_config()
    for section in REQUIRED_SECTIONS:
        assert section in config


def test_config_matches_spec_decisions():
    config = load_config()
    assert config["project"]["timezone"] == "Asia/Kolkata"
    assert config["market"]["forced_exit"] == "15:15"
    assert len(config["market"]["bar_times"]) == 7
    assert config["portfolio"]["capital"] == 100000
    assert config["portfolio"]["n_long"] == 5
    assert config["portfolio"]["n_short"] == 5
    assert config["targets"]["horizons"] == {"until_close": "close"}
    assert config["models"] == ["lightgbm", "patchtst", "tft"]
    assert config["market"]["decision_times"] == ["11:15", "12:15", "13:15", "14:15"]
    assert config["market"]["trade_first_decision"] is False
    assert config["features"]["rank_columns"] == ["oc_0", "volume_surprise"]
    assert config["eligibility"]["min_history_months"] == 12
    demergers = {(d["symbol"], d["date"]) for d in config["corporate_actions"]["demergers"]}
    assert demergers == {("SIEMENS", "2025-04-07"), ("TMPV", "2025-10-14"), ("VEDL", "2026-04-30")}


def test_env_var_overrides_config_path(tmp_path, monkeypatch):
    custom = tmp_path / "custom.yaml"
    custom.write_text(DEFAULT_CONFIG_PATH.read_text().replace("capital: 100000", "capital: 5000"))
    monkeypatch.setenv("TRADING_CONFIG", str(custom))
    assert load_config()["portfolio"]["capital"] == 5000


def test_missing_file_raises(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_missing_section_raises(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("project:\n  name: x\n")
    with pytest.raises(ConfigError, match="missing sections"):
        load_config(bad)


def test_empty_file_raises(tmp_path):
    empty = tmp_path / "empty.yaml"
    empty.write_text("")
    with pytest.raises(ConfigError, match="empty"):
        load_config(empty)


def test_resolve_path_is_absolute_under_project_root():
    config = load_config()
    assert resolve_path(config, "bars_dir") == PROJECT_ROOT / "data" / "bars"


def test_resolve_path_unknown_key_raises():
    with pytest.raises(ConfigError):
        resolve_path(load_config(), "does_not_exist")
