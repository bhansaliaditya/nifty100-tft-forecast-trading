"""Turn hourly predictions into a long/short book and simulate the fills.

A decision at the close of a bar is filled at the next bar's open and closed at
the horizon's bar, or at 15:15 when the horizon is `until_close`. A horizon that
would end after 15:15 is skipped. Nothing is held overnight.

Several decision times can be open at once (an until-close book entered at 11:15
is still on when the 12:15 book starts). Each decision gets an equal slice of the
capital, sized so that the busiest bar still sums to ₹1 lakh and not more.
Positions are fractional shares, so the slice is exact.
"""

from typing import Any

import numpy as np
import pandas as pd

from trading.eval.costs import _cost_frame

TRADE_COLUMNS = [
    "symbol",
    "timestamp",
    "horizon",
    "side",
    "weight",
    "quantity",
    "entry_time",
    "exit_time",
    "entry_price",
    "exit_price",
    "notional",
    "gross_pnl",
    "slippage",
    "cost",
    "net_pnl",
]

POSITION_COLUMNS = ["symbol", "timestamp", "side", "weight"]


def predictions_to_positions(
    predictions: pd.DataFrame,
    config: dict[str, Any],
    horizon: str | None = None,
    model: str | None = None,
) -> pd.DataFrame:
    """Long the top names and short the bottom names at each timestamp.

    Weights are signed fractions of one cohort's capital. Equal weight gives every
    selected name the same fraction. Volatility sizing puts half the cohort on
    each side and, within a side, gives more to the calmer names. On a tie, the
    alphabetically earlier symbol is taken. A name with no prediction is skipped.
    If there are not enough names for a long and a short, that timestamp is left flat.

    With `cost_hurdle`, a name is eligible only when its forecast clears
    `cost_hurdle_return`. Each name still gets its original slice, so a short
    list deploys less than the full cohort and the rest stays cash.

    TFT until close is the exception: that book may trade longs, shorts, or both.
    Every other model still needs both sides.
    """
    _require(predictions, ["symbol", "timestamp", "prediction"])
    if predictions.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("predictions has duplicate symbol and timestamp")

    n_long = int(config["portfolio"]["n_long"])
    n_short = int(config["portfolio"]["n_short"])
    if n_long < 1 or n_short < 1:
        raise ValueError("n_long and n_short must be at least 1")
    sizing = config["portfolio"]["sizing"]
    if sizing not in {"equal_weight", "volatility"}:
        raise ValueError("portfolio.sizing must be 'equal_weight' or 'volatility'")
    if sizing == "volatility" and "volatility" not in predictions.columns:
        raise ValueError("volatility sizing needs a volatility column")

    books = []
    for timestamp, group in predictions.groupby("timestamp", sort=False):
        usable = group.dropna(subset=["prediction"])
        if sizing == "volatility":
            if (usable["volatility"].dropna() <= 0).any():
                raise ValueError("volatility must be positive")
            usable = usable.dropna(subset=["volatility"])
        hurdle = _cost_hurdle(config)
        if hurdle is None:
            n_each = len(usable) // 2
            take_long = min(n_long, n_each)
            take_short = min(n_short, n_each)
            if take_long == 0 or take_short == 0:
                continue
            ordered = usable.sort_values(["prediction", "symbol"], ascending=[False, True])
            longs = ordered.head(take_long)
            shorts = (
                ordered.iloc[take_long:]
                .sort_values(["prediction", "symbol"], ascending=[True, True])
                .head(take_short)
            )
            books.append(_weigh(longs, shorts, sizing, timestamp))
            continue

        longs = (
            usable[usable["prediction"] >= hurdle]
            .sort_values(["prediction", "symbol"], ascending=[False, True])
            .head(n_long)
        )
        shorts = (
            usable[usable["prediction"] <= -hurdle]
            .sort_values(["prediction", "symbol"], ascending=[True, True])
            .head(n_short)
        )
        if not _book_allowed(longs, shorts, horizon, model):
            continue
        books.append(_weigh(longs, shorts, sizing, timestamp, n_long + n_short))

    if not books:
        return pd.DataFrame(columns=POSITION_COLUMNS)
    return pd.concat(books, ignore_index=True)


def run_backtest(
    predictions: pd.DataFrame,
    bars: pd.DataFrame,
    horizon: str,
    config: dict[str, Any],
    model: str | None = None,
) -> pd.DataFrame:
    """Simulate one horizon. One row per round trip, with costs already subtracted.

    Gross P&L uses the raw open and close. `cost` is both legs of Zerodha charges
    plus slippage, and `net_pnl` is gross minus that cost.
    """
    schedule = _schedule(config, horizon)
    _require(bars, ["symbol", "timestamp", "open", "close"])
    if bars.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("bars has duplicate symbol and timestamp")
    if config["portfolio"]["capital"] <= 0:
        raise ValueError("portfolio.capital must be positive")

    predictions = _keep_decision_times(predictions, config)
    positions = predictions_to_positions(predictions, config, horizon=horizon, model=model)
    if positions.empty:
        return _empty_trades()

    clock = positions["timestamp"].dt.strftime("%H:%M")
    positions = positions.assign(
        entry_clock=clock.map(schedule["entry_for"]),
        exit_clock=clock.map(schedule["exit_for"]),
    ).dropna(subset=["entry_clock", "exit_clock"])
    if positions.empty:
        return _empty_trades()

    gross_weight = positions["weight"].abs().groupby(positions["timestamp"]).sum()
    if (gross_weight > 1 + 1e-8).any() or (gross_weight <= 0).any():
        raise ValueError("position weights must be positive and sum to at most 1")

    positions["entry_time"] = _at_clock(positions["timestamp"], positions["entry_clock"])
    positions["exit_time"] = _at_clock(positions["timestamp"], positions["exit_clock"])
    opens = bars[["symbol", "timestamp", "open"]].rename(
        columns={"timestamp": "entry_time", "open": "entry_price"}
    )
    closes = bars[["symbol", "timestamp", "close"]].rename(
        columns={"timestamp": "exit_time", "close": "exit_price"}
    )
    trades = positions.merge(opens, on=["symbol", "entry_time"], how="left")
    trades = trades.merge(closes, on=["symbol", "exit_time"], how="left")
    trades = trades[trades["entry_price"].gt(0) & trades["exit_price"].gt(0)].copy()
    if trades.empty:
        return _empty_trades()

    slot = config["portfolio"]["capital"] / schedule["max_concurrent"]
    trades["notional"] = trades["weight"].abs() * slot
    trades["quantity"] = trades["notional"] / trades["entry_price"]
    trades["horizon"] = horizon

    entry_side = np.where(trades["side"].eq("long"), "buy", "sell")
    exit_side = np.where(trades["side"].eq("long"), "sell", "buy")
    quantity = trades["quantity"].to_numpy()
    entry_costs = _cost_frame(entry_side, quantity, trades["entry_price"].to_numpy(), config)
    exit_costs = _cost_frame(exit_side, quantity, trades["exit_price"].to_numpy(), config)
    direction = np.where(trades["side"].eq("long"), 1.0, -1.0)
    trades["gross_pnl"] = direction * quantity * (trades["exit_price"].to_numpy() - trades["entry_price"].to_numpy())
    trades["slippage"] = entry_costs["slippage"].to_numpy() + exit_costs["slippage"].to_numpy()
    trades["cost"] = entry_costs["total"].to_numpy() + exit_costs["total"].to_numpy()
    trades["net_pnl"] = trades["gross_pnl"] - trades["cost"]

    trades = trades.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    return trades[TRADE_COLUMNS]


def _weigh(
    longs: pd.DataFrame,
    shorts: pd.DataFrame,
    sizing: str,
    timestamp: Any,
    slots: int | None = None,
) -> pd.DataFrame:
    """`slots` is the full book size. Passed in, a short list keeps its cash."""
    frames = []
    if sizing == "equal_weight":
        share = 1.0 / (slots if slots is not None else len(longs) + len(shorts))
        if not longs.empty:
            frames.append(_book(longs, share, "long", timestamp))
        if not shorts.empty:
            frames.append(_book(shorts, -share, "short", timestamp))
    else:
        if slots is None:
            long_budget, short_budget = 0.5, 0.5
        else:
            # The configured book is half long and half short, so each side owns half the slots.
            side = slots / 2
            long_budget = 0.5 * len(longs) / side
            short_budget = 0.5 * len(shorts) / side
        if not longs.empty:
            frames.append(_book(longs, _inverse_vol(longs, long_budget), "long", timestamp))
        if not shorts.empty:
            frames.append(_book(shorts, _inverse_vol(shorts, -short_budget), "short", timestamp))
    return pd.concat(frames, ignore_index=True)


def _book_allowed(
    longs: pd.DataFrame,
    shorts: pd.DataFrame,
    horizon: str | None,
    model: str | None,
) -> bool:
    """TFT until close may trade one side. Every other book still needs both."""
    if longs.empty and shorts.empty:
        return False
    if model == "tft" and horizon == "until_close":
        return True
    return not longs.empty and not shorts.empty


def _cost_hurdle(config: dict[str, Any]) -> float | None:
    """Forecast size a name must clear, or None when the hurdle is off."""
    if not config["portfolio"].get("cost_hurdle"):
        return None
    cutoff = float(config["portfolio"]["cost_hurdle_return"])
    if cutoff <= 0:
        raise ValueError("portfolio.cost_hurdle_return must be positive")
    return cutoff


def _inverse_vol(book: pd.DataFrame, budget: float) -> np.ndarray:
    inverse = 1.0 / book["volatility"].to_numpy(dtype=float)
    return budget * inverse / inverse.sum()


def _book(book: pd.DataFrame, weight: Any, side: str, timestamp: Any) -> pd.DataFrame:
    out = pd.DataFrame({
        "symbol": book["symbol"].to_numpy(),
        "timestamp": timestamp,
        "side": side,
        "weight": weight,
    })
    return out


def _schedule(config: dict[str, Any], horizon: str) -> dict[str, Any]:
    """Map each decision clock to its entry and exit clocks, and how many overlap."""
    horizons = config["targets"]["horizons"]
    if horizon not in horizons:
        known = ", ".join(horizons)
        raise ValueError(f"Unknown horizon {horizon!r}. Known horizons: {known}")

    bar_times = config["market"]["bar_times"]
    position = {bar: index for index, bar in enumerate(bar_times)}
    steps = horizons[horizon]
    forced_exit = config["market"]["forced_exit"]
    entry_for: dict[str, str] = {}
    exit_for: dict[str, str] = {}
    windows: list[tuple[int, int]] = []
    for decision in config["market"]["decision_times"]:
        start = position[decision]
        entry = start + 1
        if entry >= len(bar_times):
            continue
        exit_at = position[forced_exit] if steps == "close" else start + int(steps)
        if exit_at >= len(bar_times) or exit_at < entry:
            continue
        entry_for[decision] = bar_times[entry]
        exit_for[decision] = bar_times[exit_at]
        windows.append((entry, exit_at))

    if not windows:
        raise ValueError(f"Horizon {horizon!r} has no valid holding window")

    max_concurrent = max(
        sum(1 for entry, exit_at in windows if entry <= bar <= exit_at)
        for bar in range(len(bar_times))
    )
    return {"entry_for": entry_for, "exit_for": exit_for, "max_concurrent": max_concurrent}


def _at_clock(timestamps: pd.Series, clocks: pd.Series) -> pd.Series:
    hours = clocks.str.slice(0, 2).astype(int)
    minutes = clocks.str.slice(3, 5).astype(int)
    return timestamps.dt.normalize() + pd.to_timedelta(hours, unit="h") + pd.to_timedelta(minutes, unit="m")


def _keep_decision_times(predictions: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Drop clocks the config no longer trades. Older files may still hold 10:15."""
    if predictions.empty or "timestamp" not in predictions.columns:
        return predictions
    clocks = pd.to_datetime(predictions["timestamp"]).dt.strftime("%H:%M")
    return predictions.loc[clocks.isin(config["market"]["decision_times"])].copy()


def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame(columns=TRADE_COLUMNS)


def _require(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
