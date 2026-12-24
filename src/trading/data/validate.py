from datetime import date
from typing import Any

import numpy as np
import pandas as pd

FAIL_CHECKS = ("duplicate_timestamps", "nonpositive_prices")
WARN_CHECKS = (
    "ohlc_violations",
    "off_schedule_bars",
    "weekend_bars",
    "incomplete_days",
    "missing_days",
    "extra_days",
    "zero_volume_bars",
    "large_jumps",
)


def trading_calendar(reference_bars: pd.DataFrame) -> dict[date, frozenset[str]]:
    """Bar times per trading day, taken from the reference instrument (Nifty 50).

    This captures special sessions (Muhurat, Saturday and Budget-day sessions) exactly as the
    market ran them, so stocks are only flagged for gaps the reference does not have.
    """
    ts = reference_bars["timestamp"]
    times = ts.dt.strftime("%H:%M")
    return {day: frozenset(group) for day, group in times.groupby(ts.dt.date)}


def validate_bars(
    bars: pd.DataFrame,
    symbol: str,
    kind: str,
    config: dict[str, Any],
    calendar: dict[date, frozenset[str]] | None = None,
) -> dict[str, Any]:
    """Run data-quality checks on one instrument's bars and return a one-row report.

    Without a calendar, bars are checked against the regular schedule in config (use this for
    the reference itself, which surfaces special sessions). With a calendar, bars are checked
    against the reference's bars for each day.

    `status` is "fail" for errors that make the data unusable, "warn" for issues to review,
    and "ok" otherwise. A few bad-OHLC bars (isolated feed glitches) are a warning; more than
    `max_ohlc_violations` is a failure. Count fields hold the number of offending bars or days;
    `examples` lists a few of them.
    """
    bar_times = config["market"]["bar_times"]
    max_jump = config["validation"]["max_abs_bar_return"]
    max_examples = config["validation"]["max_examples"]
    max_ohlc_violations = config["validation"]["max_ohlc_violations"]

    report: dict[str, Any] = {"symbol": symbol, "kind": kind, "rows": len(bars)}
    if bars.empty:
        return {**report, "status": "fail", "examples": "no bars"}

    ts = bars["timestamp"]
    days = ts.dt.date
    times = ts.dt.strftime("%H:%M")
    examples: list[str] = []

    def record(name: str, mask: pd.Series, label: pd.Series | None = None) -> None:
        report[name] = int(mask.sum())
        if mask.any():
            shown = (label if label is not None else ts.astype(str))[mask].head(3).tolist()
            examples.append(f"{name}: {', '.join(map(str, shown))}")

    report["first_bar"] = ts.min().isoformat()
    report["last_bar"] = ts.max().isoformat()
    report["trading_days"] = int(days.nunique())

    record("duplicate_timestamps", ts.duplicated(keep=False))

    present_times = times.groupby(days).agg(frozenset)
    if calendar is None:
        expected = {day: frozenset(bar_times) for day in present_times.index}
        record("weekend_bars", ts.dt.day_of_week >= 5)
    else:
        expected = {d: t for d, t in calendar.items() if days.min() <= d <= days.max()}
        missing = sorted(set(expected) - set(present_times.index))
        extra = sorted(set(present_times.index) - set(calendar))
        report["missing_days"] = len(missing)
        report["extra_days"] = len(extra)
        if missing:
            examples.append("missing_days: " + ", ".join(map(str, missing[:3])))
        if extra:
            examples.append("extra_days: " + ", ".join(map(str, extra[:3])))

    allowed = days.map(lambda d: expected.get(d, frozenset()))
    record("off_schedule_bars", pd.Series(
        [t not in a for t, a in zip(times, allowed)], index=bars.index, dtype=bool))

    short_days = {
        day: len(expected[day] & got)
        for day, got in present_times.items()
        if day in expected and not expected[day] <= got
    }
    report["incomplete_days"] = len(short_days)
    if short_days:
        examples.append("incomplete_days: " + ", ".join(
            f"{d} ({n}/{len(expected[d])} bars)" for d, n in list(short_days.items())[:3]))

    o, h, l, c = (bars[col] for col in ("open", "high", "low", "close"))
    record("ohlc_violations", (h < np.maximum(o, c)) | (l > np.minimum(o, c)) | (h < l))
    record("nonpositive_prices", (bars[["open", "high", "low", "close"]] <= 0).any(axis=1))

    if kind == "stock":
        record("zero_volume_bars", bars["volume"] <= 0)
    else:
        report["zero_volume_bars"] = 0

    log_ret = np.log(c / c.shift(1))
    jumps = log_ret.abs() > np.log1p(max_jump)
    jump_labels = ts.astype(str) + " (" + (np.expm1(log_ret) * 100).round(1).astype(str) + "%)"
    report["large_jumps"] = int(jumps.sum())
    if jumps.any():
        examples.append("large_jumps: " + ", ".join(jump_labels[jumps].head(max_examples).tolist()))

    for name in WARN_CHECKS:
        report.setdefault(name, 0)

    if any(report[name] for name in FAIL_CHECKS) or report["ohlc_violations"] > max_ohlc_violations:
        status = "fail"
    elif any(report[name] for name in WARN_CHECKS):
        status = "warn"
    else:
        status = "ok"
    report["status"] = status
    report["examples"] = " | ".join(examples)
    return report
