import json

import pandas as pd

from trading.dashboard.auth import access_mode, passwords_match, public_mode
from trading.dashboard.loaders import (
    equity_from_windows,
    latest_ranking,
    load_dashboard,
    picks_from_signals,
    summarize_health_detail,
    top_and_bottom,
)


def test_public_mode_flags():
    assert public_mode("1") is True
    assert public_mode("true") is True
    assert public_mode("") is False
    assert public_mode("0") is False


def test_password_gate():
    assert passwords_match("secret", "secret") is True
    assert passwords_match("secret", "other") is False
    assert passwords_match("secret", "") is False
    assert access_mode(public=True, password="") == "public"
    assert access_mode(public=False, password="secret") == "private"
    assert access_mode(public=False, password="") == "locked"


def test_latest_ranking_and_hurdle_picks(config):
    stamp = pd.Timestamp("2026-12-23 14:15:00", tz="Asia/Kolkata")
    rows = []
    for i, symbol in enumerate(["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "III", "JJJ", "KKK", "LLL"]):
        pred = 0.02 - i * 0.004
        rows.append({"symbol": symbol, "timestamp": stamp, "horizon": "until_close", "prediction": pred, "last_close": 100.0})
    signals = pd.DataFrame(rows)
    ranked = latest_ranking(signals, "until_close", {"until_close": 0.01})
    assert list(ranked["symbol"][:2]) == ["AAA", "BBB"]
    assert ranked.loc[0, "high"] > ranked.loc[0, "prediction"]
    shown = top_and_bottom(ranked, 5)
    assert list(shown["symbol"]) == ["AAA", "BBB", "CCC", "DDD", "EEE", "HHH", "III", "JJJ", "KKK", "LLL"]
    assert list(shown["rank"]) == [1, 2, 3, 4, 5, 8, 9, 10, 11, 12]
    picks = picks_from_signals(signals, config)
    assert set(picks["side"]) == {"long", "short"}
    assert (picks.loc[picks["side"] == "long", "prediction"] >= 0.005).all()
    assert (picks.loc[picks["side"] == "short", "prediction"] <= -0.005).all()


def test_hurdle_skips_when_one_side_is_empty(config):
    stamp = pd.Timestamp("2026-12-23 14:15:00", tz="Asia/Kolkata")
    signals = pd.DataFrame([
        {"symbol": "AAA", "timestamp": stamp, "horizon": "until_close", "prediction": 0.02},
        {"symbol": "BBB", "timestamp": stamp, "horizon": "until_close", "prediction": 0.01},
        {"symbol": "CCC", "timestamp": stamp, "horizon": "until_close", "prediction": 0.001},
    ])
    picks = picks_from_signals(signals, config)
    assert picks.empty

    from pathlib import Path

    folder = Path(config["paths"]["models_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "champion_v1.json").write_text('{"model": "tft", "version": "champion_v1"}')
    picks = picks_from_signals(signals, config)
    assert set(picks["symbol"]) == {"AAA", "BBB"}
    assert set(picks["side"]) == {"long"}
    assert set(picks["horizon"]) == {"until_close"}


def test_equity_from_windows_starts_at_capital():
    windows = pd.DataFrame([
        {"model": "tft", "horizon": "next_3h", "test_start": "2023-02-01 00:00:00+05:30", "pnl": -10.0},
        {"model": "tft", "horizon": "until_close", "test_start": "2023-02-01 00:00:00+05:30", "pnl": 4.0},
        {"model": "tft", "horizon": "next_3h", "test_start": "2023-03-01 00:00:00+05:30", "pnl": 1.0},
        {"model": "tft", "horizon": "until_close", "test_start": "2023-03-01 00:00:00+05:30", "pnl": 2.0},
    ])
    equity = equity_from_windows(windows, 100000)
    both = equity.loc[equity["horizon"] == "both"].sort_values("date")
    assert both.iloc[0]["equity"] == 99994.0
    assert both.iloc[-1]["equity"] == 99997.0


def test_health_summary_counts_fetch_errors():
    detail = json.dumps({
        "fetch_errors": {"ABB": "timeout", "TCS": "timeout"},
        "missing_weights": [],
        "champion": {"model": "tft"},
    })
    summary = summarize_health_detail(detail)
    assert summary["n_fetch_errors"] == 2
    assert summary["champion"]["model"] == "tft"


def test_public_loader_reads_snapshot(tmp_path, config):
    demo = tmp_path / "demo"
    demo.mkdir()
    pd.DataFrame([{"model": "tft", "horizon": "both", "pnl": -1.0, "ic": 0.1, "hit_rate": 0.5, "sharpe": -1, "max_drawdown": -0.01, "turnover": 0.2}]).to_csv(demo / "leaderboard.csv", index=False)
    pd.DataFrame([{"model": "tft", "horizon": "both", "test_start": "2023-02-01", "pnl": -1.0}]).to_csv(demo / "leaderboard_windows.csv", index=False)
    pd.DataFrame([{"symbol": "AAA", "timestamp": "2026-12-23T14:15:00+05:30", "horizon": "until_close", "prediction": 0.01}]).to_csv(demo / "live_signals.csv", index=False)
    (demo / "champion_v1.json").write_text(json.dumps({"model": "tft", "lockbox_pnl": -1.0}))
    (demo / "residual_bands.json").write_text(json.dumps({"until_close": 0.01}))
    data = load_dashboard(config, public=True, demo_dir=demo)
    assert data.source == "demo"
    assert data.mode == "public"
    assert data.champion["model"] == "tft"
    assert len(data.signals) == 1
    assert data.bands["until_close"] == 0.01
    assert list(data.picks["symbol"]) == ["AAA"]
    assert list(data.picks["side"]) == ["long"]
