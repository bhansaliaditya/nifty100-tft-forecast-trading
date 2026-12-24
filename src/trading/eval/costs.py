"""Zerodha MIS charges for one filled order.

Rates come from config, which was checked against https://zerodha.com/charges/.
Slippage is included here as a rupee cost. The backtest keeps bar prices unchanged
and subtracts this total, which is the same as filling at a worse price.

Not included, because they do not apply or do not move the result at this size:
the NSE investor-protection charge (₹0.01 per crore), DP charges (delivery sells
only), and Zerodha's ₹50 call-and-trade fee. We exit ourselves at 15:15, so the
broker's automatic square-off never places that order.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Order:
    """One filled order. `price` is the bar price, before slippage."""  

    side: str
    quantity: float
    price: float
    symbol: str = ""

    def __post_init__(self) -> None:
        if self.side not in {"buy", "sell"}:
            raise ValueError("side must be 'buy' or 'sell'")
        if self.quantity <= 0 or self.price <= 0:
            raise ValueError("quantity and price must be positive")


@dataclass(frozen=True)
class CostBreakdown:
    turnover: float
    brokerage: float
    stt: float
    exchange: float
    sebi: float
    stamp: float
    gst: float
    slippage: float
    total: float


def round_trip_cost_rate(config: dict[str, Any], notional: float | None = None) -> float:
    """Fraction of notional that a buy plus a sell costs, including slippage.

    The default notional is one equal-weight name in a full book. At that size the
    ₹20 brokerage cap does not apply, so the rate is the one our orders actually pay.
    """
    if notional is None:
        names = config["portfolio"]["n_long"] + config["portfolio"]["n_short"]
        notional = config["portfolio"]["capital"] / names
    buy = zerodha_intraday_costs(Order("buy", quantity=1, price=notional), config)
    sell = zerodha_intraday_costs(Order("sell", quantity=1, price=notional), config)
    return (buy.total + sell.total) / notional


def zerodha_intraday_costs(order: Order, config: dict[str, Any]) -> CostBreakdown:
    """Statutory MIS charges plus slippage, in rupees, for a single fill."""
    frame = _cost_frame(
        np.array([order.side]),
        np.array([order.quantity], dtype=float),
        np.array([order.price], dtype=float),
        config,
    )
    row = frame.iloc[0]
    return CostBreakdown(*(float(row[name]) for name in frame.columns))


def _cost_frame(
    side: np.ndarray,
    quantity: np.ndarray,
    price: np.ndarray,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Same charges as `zerodha_intraday_costs`, for many fills at once."""
    rates = config["costs"]
    for key in (
        "brokerage_pct",
        "brokerage_cap_inr",
        "stt_sell_pct",
        "exchange_txn_pct",
        "sebi_pct",
        "stamp_duty_buy_pct",
        "gst_pct",
        "slippage_bps",
    ):
        if rates[key] < 0:
            raise ValueError(f"costs.{key} cannot be negative")
    if not np.isin(side, ["buy", "sell"]).all():
        raise ValueError("side must be buy or sell")
    if np.any(quantity <= 0) or np.any(price <= 0):
        raise ValueError("quantity and price must be positive")

    turnover = quantity * price
    brokerage = np.minimum(rates["brokerage_cap_inr"], rates["brokerage_pct"] * turnover)
    exchange = rates["exchange_txn_pct"] * turnover
    sebi = rates["sebi_pct"] * turnover
    stt = np.where(side == "sell", rates["stt_sell_pct"] * turnover, 0.0)
    stamp = np.where(side == "buy", rates["stamp_duty_buy_pct"] * turnover, 0.0)
    gst = rates["gst_pct"] * (brokerage + exchange + sebi)
    slippage = turnover * rates["slippage_bps"] / 10_000
    total = brokerage + stt + exchange + sebi + stamp + gst + slippage
    return pd.DataFrame({
        "turnover": turnover,
        "brokerage": brokerage,
        "stt": stt,
        "exchange": exchange,
        "sebi": sebi,
        "stamp": stamp,
        "gst": gst,
        "slippage": slippage,
        "total": total,
    })
