"""Scores from section 9 of the spec.

Information coefficient and hit rate score every name, not only the ten that
were traded. Sharpe, drawdown, turnover, and P&L score the simulated book.
Sharpe uses the daily net P&L divided by capital, with a sample standard
deviation and 252 trading days. Drawdown is measured from the starting capital
and is zero or negative. Turnover is the average daily traded notional (entry
plus exit) divided by capital.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass(frozen=True)
class Metrics:
    ic: float
    rank_ic: float
    hit_rate: float
    sharpe: float
    max_drawdown: float
    turnover: float
    pnl: float
    pnl_by_horizon: dict[str, float]
    costs: float
    gross_pnl: float
    n_trades: int
    n_days: int


def compute_metrics(
    predictions: pd.DataFrame,
    actuals: pd.DataFrame,
    trades: pd.DataFrame,
    config: dict[str, Any],
) -> Metrics:
    """IC against `actuals` (column `actual`) and trading stats from `trades`."""
    ic, rank_ic, hit_rate = _prediction_scores(predictions, actuals)
    trading = _trading_scores(trades, float(config["portfolio"]["capital"]))
    return Metrics(ic=ic, rank_ic=rank_ic, hit_rate=hit_rate, **trading)


def _prediction_scores(predictions: pd.DataFrame, actuals: pd.DataFrame) -> tuple[float, float, float]:
    _require(predictions, ["symbol", "timestamp", "prediction"])
    _require(actuals, ["symbol", "timestamp", "actual"])
    if predictions.duplicated(["symbol", "timestamp"]).any() or actuals.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("predictions and actuals must have one row per symbol and timestamp")

    merged = predictions.merge(actuals, on=["symbol", "timestamp"], how="inner")
    merged = merged.dropna(subset=["prediction", "actual"])
    ic_values = []
    rank_values = []
    for _, group in merged.groupby("timestamp", sort=False):
        if len(group) < 2:
            continue
        pearson = group["prediction"].corr(group["actual"])
        spearman = group["prediction"].rank().corr(group["actual"].rank())
        if pd.notna(pearson):
            ic_values.append(float(pearson))
        if pd.notna(spearman):
            rank_values.append(float(spearman))

    signed = np.sign(merged["prediction"]) * np.sign(merged["actual"])
    scored = signed[signed != 0]
    hit_rate = float((scored > 0).mean()) if len(scored) else float("nan")
    return _mean(ic_values), _mean(rank_values), hit_rate


def _trading_scores(trades: pd.DataFrame, capital: float) -> dict[str, Any]:
    empty = {
        "sharpe": float("nan"),
        "max_drawdown": 0.0,
        "turnover": 0.0,
        "pnl": 0.0,
        "pnl_by_horizon": {},
        "costs": 0.0,
        "gross_pnl": 0.0,
        "n_trades": 0,
        "n_days": 0,
    }
    if trades.empty:
        return empty

    _require(trades, ["net_pnl", "gross_pnl", "cost", "quantity", "entry_price", "exit_price", "exit_time"])
    if capital <= 0:
        raise ValueError("portfolio.capital must be positive")

    daily = trades.groupby(trades["exit_time"].dt.date, sort=True)["net_pnl"].sum()
    returns = daily / capital
    sharpe = float("nan")
    if len(returns) > 1:
        deviation = float(returns.std(ddof=1))
        if deviation > 0:
            sharpe = float(returns.mean() / deviation * np.sqrt(TRADING_DAYS))

    equity = pd.concat([pd.Series([capital]), capital + daily.cumsum()], ignore_index=True)
    drawdown = equity / equity.cummax() - 1
    traded = (trades["quantity"] * trades["entry_price"] + trades["quantity"] * trades["exit_price"]).sum()
    by_horizon = {}
    if "horizon" in trades.columns:
        by_horizon = {str(name): float(value) for name, value in trades.groupby("horizon")["net_pnl"].sum().items()}

    return {
        "sharpe": sharpe,
        "max_drawdown": float(drawdown.min()),
        "turnover": float(traded / (capital * len(daily))),
        "pnl": float(trades["net_pnl"].sum()),
        "pnl_by_horizon": by_horizon,
        "costs": float(trades["cost"].sum()),
        "gross_pnl": float(trades["gross_pnl"].sum()),
        "n_trades": int(len(trades)),
        "n_days": int(len(daily)),
    }


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def _require(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
