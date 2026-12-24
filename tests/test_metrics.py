import math

import pandas as pd
import pytest

from trading.eval.metrics import compute_metrics


def _at(day, clock):
    return pd.Timestamp(f"{day} {clock}:00", tz="Asia/Kolkata")


def test_ic_is_the_average_cross_sectional_correlation(config):
    morning = _at("2024-01-02", "10:15")
    later = _at("2024-01-02", "11:15")
    predictions = pd.DataFrame({
        "symbol": ["A", "B", "C", "A", "B"],
        "timestamp": [morning, morning, morning, later, later],
        "prediction": [1.0, 2.0, 3.0, 1.0, -1.0],
    })
    actuals = pd.DataFrame({
        "symbol": ["A", "B", "C", "A", "B"],
        "timestamp": [morning, morning, morning, later, later],
        "actual": [1.0, 10.0, 100.0, -1.0, 1.0],
    })

    metrics = compute_metrics(predictions, actuals, pd.DataFrame(), config)

    # Morning ranks agree, so its rank IC is +1. The later hour is exactly reversed.
    assert metrics.rank_ic == pytest.approx(0.0)
    assert metrics.ic < 0
    # Three morning calls are right and both later calls are wrong.
    assert metrics.hit_rate == pytest.approx(0.6)
    assert math.isnan(metrics.sharpe)
    assert metrics.pnl == 0


def test_sharpe_drawdown_turnover_and_pnl_by_horizon(config):
    trades = pd.DataFrame({
        "horizon": ["next_3h", "next_3h", "until_close"],
        "net_pnl": [10.0, -4.0, -20.0],
        "gross_pnl": [12.0, -2.0, -18.0],
        "cost": [2.0, 2.0, 2.0],
        "quantity": [1.0, 1.0, 2.0],
        "entry_price": [100.0, 100.0, 50.0],
        "exit_price": [100.0, 100.0, 50.0],
        "exit_time": [_at("2024-01-02", "11:15"), _at("2024-01-02", "12:15"), _at("2024-01-03", "15:15")],
    })
    metrics = compute_metrics(pd.DataFrame({"symbol": [], "timestamp": [], "prediction": []}),
                              pd.DataFrame({"symbol": [], "timestamp": [], "actual": []}),
                              trades, config)

    daily = pd.Series([6.0, -20.0]) / config["portfolio"]["capital"]
    expected_sharpe = daily.mean() / daily.std(ddof=1) * (252 ** 0.5)
    assert metrics.sharpe == pytest.approx(expected_sharpe)
    assert metrics.pnl == pytest.approx(-14)
    assert metrics.costs == pytest.approx(6)
    assert metrics.gross_pnl == pytest.approx(-8)
    assert metrics.pnl_by_horizon == {"next_3h": 6.0, "until_close": -20.0}
    assert metrics.n_trades == 3
    assert metrics.n_days == 2
    # Traded notional is 100+100, 100+100, and 100+100, over two days, on ₹1 lakh.
    assert metrics.turnover == pytest.approx(600 / (100_000 * 2))
    # Peak equity is 100006, then the book finishes at 99986.
    assert metrics.max_drawdown == pytest.approx(99_986 / 100_006 - 1)


def test_unknown_horizon_is_rejected(config):
    from trading.eval.backtest import run_backtest

    with pytest.raises(ValueError, match="Unknown horizon"):
        run_backtest(pd.DataFrame(), pd.DataFrame(), "next_week", config)
