from typing import Any

import numpy as np
import pandas as pd


def make_targets(df: pd.DataFrame, horizons: dict[str, Any], config: dict[str, Any]) -> pd.DataFrame:
    """Forward log returns from the next bar's open, for each horizon.

    A decision at the close of a bar enters at the open of the next bar the same day.
    `until_close` exits at the 15:15 close. A numeric horizon exits that many
    bars after the decision. The horizon is left empty when the
    exit bar is missing or would fall after 15:15, so nothing crosses into the next day.
    Rows that are not decision times are empty too. Muhurat bars are not decision times.

    Intraday targets never include the overnight demerger jump, which sits between the
    previous close and the demerger day's open. That jump is removed from features instead.
    """
    if config["targets"]["return_type"] != "log":
        raise ValueError("Only log return targets are supported")

    bar_times = config["market"]["bar_times"]
    decision_times = set(config["market"]["decision_times"])
    forced_exit = config["market"]["forced_exit"]
    position = {bar: i for i, bar in enumerate(bar_times)}

    work = _with_clock(df)
    opens = work[["symbol", "date", "time", "open"]].rename(columns={"time": "entry_time", "open": "entry_open"})
    closes = work[["symbol", "date", "time", "close"]].rename(columns={"time": "exit_time", "close": "exit_close"})

    out = work[["symbol", "timestamp", "date", "time"]].copy()
    entry_for = {
        bar: bar_times[i + 1]
        for bar, i in position.items()
        if bar in decision_times and i + 1 < len(bar_times)
    }
    out["entry_time"] = out["time"].map(entry_for)
    out = out.merge(opens, on=["symbol", "date", "entry_time"], how="left")

    for name, steps in horizons.items():
        if steps == "close":
            exit_for = {bar: forced_exit for bar in entry_for}
        else:
            exit_for = {
                bar: bar_times[i + int(steps)]
                for bar, i in position.items()
                if bar in entry_for and i + int(steps) < len(bar_times)
            }
        step = out[["symbol", "date", "time", "entry_time", "entry_open"]].copy()
        step["exit_time"] = step["time"].map(exit_for)
        step = step.merge(closes, on=["symbol", "date", "exit_time"], how="left")
        valid = step["entry_open"].notna() & step["exit_close"].notna() & step["exit_time"].notna()
        out[f"target_{name}"] = np.where(valid, np.log(step["exit_close"] / step["entry_open"]), np.nan)

    columns = ["symbol", "timestamp"] + [f"target_{name}" for name in horizons]
    return out[columns].reset_index(drop=True)


def _with_clock(df: pd.DataFrame) -> pd.DataFrame:
    missing = {"symbol", "timestamp", "open", "close"} - set(df.columns)
    if missing:
        raise ValueError(f"Bars are missing columns: {sorted(missing)}")
    work = df.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    work["date"] = work["timestamp"].dt.date
    work["time"] = work["timestamp"].dt.strftime("%H:%M")
    return work
