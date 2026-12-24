"""Walk-forward splits.

Each fold trains on a rolling window and tests on the next calendar month. One trading day
is left empty between them (the embargo). Training rows whose label reaches the test month
are removed (the purge). The last months of data are a lockbox: no fold trains or tests there.
"""

from dataclasses import dataclass
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from trading.config import ConfigError


@dataclass(frozen=True)
class Split:
    """One walk-forward fold. Boundaries are inclusive at the start and exclusive at the end."""

    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    symbols: tuple[str, ...]


@dataclass(frozen=True)
class WalkForward:
    folds: tuple[Split, ...]
    lockbox_start: pd.Timestamp
    lockbox_end: pd.Timestamp


def walk_forward_splits(bars: pd.DataFrame, config: dict[str, Any]) -> WalkForward:
    """Build the rolling monthly folds for `bars` (columns `symbol` and `timestamp`).

    A symbol is included in a fold only when its first bar is at least
    `min_history_months` before that fold's test month. Nifty and VIX are context,
    not traded symbols, so they are never included.
    """
    evaluation = config["evaluation"]
    if evaluation["window"] != "rolling":
        raise ConfigError("walk_forward_splits only builds rolling windows")
    train_months = evaluation["train_months"]
    if not isinstance(train_months, int) or train_months < 1:
        raise ConfigError("evaluation.train_months must be set before building splits")

    tz = ZoneInfo(config["project"]["timezone"])
    days = _trading_days(bars, config, tz)
    if len(days) == 0:
        raise ConfigError("No trading days in the bars passed to walk_forward_splits")

    lockbox_start, lockbox_end = _lockbox(days, evaluation["lockbox_months"])
    usable = days[days < lockbox_start]
    embargo = int(evaluation["embargo_trading_days"])
    step = int(evaluation["step_months"])
    test_months = int(evaluation["test_months"])
    history = pd.DateOffset(months=int(config["eligibility"]["min_history_months"]))
    first_bar = _first_bars(bars, tz)
    context = {config["features"]["nifty_symbol"], config["features"]["vix_symbol"]}

    folds = []
    for month in _month_starts(usable, step):
        test_days = _days_in_months(days, month, test_months)
        test_days = test_days[test_days < lockbox_start]
        if len(test_days) == 0:
            continue
        test_pos = int(days.get_indexer([test_days[0]])[0])
        train_pos = test_pos - embargo - 1
        if train_pos < 0:
            continue
        train_end_day = days[train_pos]
        window_start = train_end_day - pd.DateOffset(months=train_months)
        if window_start < days[0]:
            continue
        train_start_day = _on_or_after(days, window_start)
        if train_start_day is None or train_start_day > train_end_day:
            continue

        test_start = test_days[0]
        test_month = test_start.replace(day=1)
        symbols = tuple(
            sorted(
                symbol
                for symbol, started in first_bar.items()
                if symbol not in context and started <= test_month - history
            )
        )
        folds.append(
            Split(
                fold=len(folds),
                train_start=train_start_day,
                train_end=_next_day(train_end_day),
                test_start=test_start,
                test_end=_next_day(test_days[-1]),
                symbols=symbols,
            )
        )
    return WalkForward(folds=tuple(folds), lockbox_start=lockbox_start, lockbox_end=lockbox_end)


def training_row_mask(
    timestamps: pd.Series,
    split: Split,
    config: dict[str, Any],
    label_end: pd.Series | None = None,
) -> pd.Series:
    """True for rows a model may train on for this fold.

    Keeps rows inside the training window whose label ends before the test starts.
    A label that reaches into the test month is purged. With no explicit label end,
    the label is assumed to finish at the same day's forced exit (15:15), which is
    as far as any of our targets look.
    """
    tz = ZoneInfo(config["project"]["timezone"])
    ts = _as_tz(timestamps, tz)
    if label_end is None:
        hour, minute = (int(part) for part in config["market"]["forced_exit"].split(":"))
        label_end = ts.dt.normalize() + pd.Timedelta(hours=hour, minutes=minute)
    else:
        label_end = _as_tz(label_end, tz)
    keep = (ts >= split.train_start) & (ts < split.train_end) & (label_end < split.test_start)
    return pd.Series(keep.to_numpy(), index=timestamps.index)


def _trading_days(bars: pd.DataFrame, config: dict[str, Any], tz: ZoneInfo) -> pd.DatetimeIndex:
    missing = {"symbol", "timestamp"} - set(bars.columns)
    if missing:
        raise ConfigError(f"Bars are missing columns: {sorted(missing)}")
    reference = config["validation"]["calendar_reference"]
    pool = bars[bars["symbol"] == reference] if (bars["symbol"] == reference).any() else bars
    stamps = _as_tz(pool["timestamp"], tz)
    days = pd.DatetimeIndex(sorted(stamps.dt.normalize().unique()))
    return days


def _first_bars(bars: pd.DataFrame, tz: ZoneInfo) -> dict[str, pd.Timestamp]:
    stamps = _as_tz(bars["timestamp"], tz)
    first = stamps.groupby(bars["symbol"], sort=False).min()
    return {symbol: pd.Timestamp(value) for symbol, value in first.items()}


def _lockbox(days: pd.DatetimeIndex, months: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The last `months` calendar months, including a partial final month."""
    last = days[-1]
    lockbox_start = (last.replace(day=1) - pd.DateOffset(months=months - 1)).replace(day=1)
    if lockbox_start.tzinfo is None:
        lockbox_start = lockbox_start.tz_localize(last.tz)
    lockbox_end = _next_day(last)
    return pd.Timestamp(lockbox_start), lockbox_end


def _month_starts(days: pd.DatetimeIndex, step: int) -> list[pd.Timestamp]:
    months = []
    seen: set[tuple[int, int]] = set()
    for day in days:
        key = (day.year, day.month)
        if key in seen:
            continue
        seen.add(key)
        months.append(day.replace(day=1))
    return months[::step]


def _days_in_months(days: pd.DatetimeIndex, month_start: pd.Timestamp, n_months: int) -> pd.DatetimeIndex:
    month_end = month_start + pd.DateOffset(months=n_months)
    return days[(days >= month_start) & (days < month_end)]


def _on_or_after(days: pd.DatetimeIndex, moment: pd.Timestamp) -> pd.Timestamp | None:
    if moment.tzinfo is None:
        moment = moment.tz_localize(days.tz)
    later = days[days >= moment.normalize()]
    if len(later) == 0:
        return None
    return later[0]


def _next_day(day: pd.Timestamp) -> pd.Timestamp:
    return (day + pd.Timedelta(days=1)).normalize()


def _as_tz(values: pd.Series, tz: ZoneInfo) -> pd.Series:
    stamps = pd.to_datetime(values)
    if stamps.dt.tz is None:
        return stamps.dt.tz_localize(tz)
    return stamps.dt.tz_convert(tz)
