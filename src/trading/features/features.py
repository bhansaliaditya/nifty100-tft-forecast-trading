from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

FLAGS = ["eligible", "is_decision"]


def feature_columns(config: dict[str, Any]) -> list[str]:
    """Column names `make_features` adds, in order, excluding the eligibility flags."""
    features = config["features"]
    lags = [f"oc_{lag}" for lag in features["return_lags"]]
    vols = [f"vol_{window}" for window in features["vol_windows"]]
    ranks = [f"{column}_rank" for column in features["rank_columns"]]
    return [
        "overnight_gap",
        *lags,
        "session_return",
        *vols,
        "minute_of_day",
        "volume_surprise",
        "nifty_oc",
        "excess_oc",
        "industry_oc",
        "vix_level",
        "vix_change",
        *ranks,
    ]


def make_features(
    df: pd.DataFrame,
    market_df: pd.DataFrame,
    config: dict[str, Any],
    industry: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Build the Phase 2 feature list for every stock bar.

    Every value at a bar uses only that bar and earlier ones. Returns are open-to-close,
    so the overnight gap is its own column and is never folded into a bar's return.

    The overnight gap on a demerger day is the unadjusted jump, so it is removed. Lagged
    returns and trailing volatility whose window reaches before that day are removed too.
    A stock is `eligible` once it has `min_history_months` of bars. Ranks use eligible
    stocks only.
    """
    features_cfg = config["features"]
    work = _prepare(df)
    work = _add_returns(work, features_cfg["return_lags"])
    work = _add_volatility(work, features_cfg["vol_windows"])
    work = _add_volume_surprise(work, features_cfg["volume_lookback"], features_cfg["volume_min_periods"])
    work = _add_overnight_gap(work, config["market"]["bar_times"][0], config["market"]["forced_exit"])
    work = _add_market(work, market_df, features_cfg["nifty_symbol"], features_cfg["vix_symbol"],
                       config["market"]["forced_exit"])
    work["industry_oc"] = _industry_return(work, industry)
    work = _mask_demerger_lookback(work, config["corporate_actions"]["demergers"],
                                   features_cfg["return_lags"], features_cfg["vol_windows"])
    work["eligible"] = _eligible(work, config["eligibility"]["min_history_months"])
    work["is_decision"] = work["time"].isin(config["market"]["decision_times"])
    work["minute_of_day"] = work["timestamp"].dt.hour * 60 + work["timestamp"].dt.minute

    ranked = cross_sectional_rank(work, features_cfg["rank_columns"], eligible_only=True)
    columns = ["symbol", "timestamp", *feature_columns(config), *FLAGS]
    return ranked[columns].reset_index(drop=True)


def cross_sectional_rank(
    df: pd.DataFrame,
    columns: list[str],
    by: str = "timestamp",
    eligible_only: bool = False,
) -> pd.DataFrame:
    """Percentile rank of each column across stocks at the same time.

    Ranks are between 0 and 1. With `eligible_only`, stocks that are not yet eligible
    are left out of the ranking and get an empty rank.
    """
    out = df.copy()
    pool = out[out["eligible"]] if eligible_only else out
    for column in columns:
        out[f"{column}_rank"] = pool.groupby(by)[column].rank(method="average", pct=True)
    return out


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    missing = {"symbol", "timestamp", "open", "close", "volume"} - set(df.columns)
    if missing:
        raise ValueError(f"Bars are missing columns: {sorted(missing)}")
    work = df.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    work["date"] = work["timestamp"].dt.date
    work["time"] = work["timestamp"].dt.strftime("%H:%M")
    work["oc"] = np.log(work["close"] / work["open"])
    return work


def _add_returns(work: pd.DataFrame, lags: list[int]) -> pd.DataFrame:
    grouped = work.groupby("symbol", sort=False)["oc"]
    for lag in lags:
        work[f"oc_{lag}"] = grouped.shift(lag)
    day_open = work.groupby(["symbol", "date"], sort=False)["open"].transform("first")
    work["session_return"] = np.log(work["close"] / day_open)
    return work


def _add_volatility(work: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    grouped = work.groupby("symbol", sort=False)["oc"]
    for window in windows:
        work[f"vol_{window}"] = grouped.transform(lambda s, w=window: s.rolling(w, min_periods=w).std())
    return work


def _add_volume_surprise(work: pd.DataFrame, lookback: int, min_periods: int) -> pd.DataFrame:
    """Current bar's rupee volume divided by the median of earlier bars at the same clock time."""
    work["rupee"] = work["close"] * work["volume"]
    baseline = work.groupby(["symbol", "time"], sort=False)["rupee"].transform(
        lambda s, n=lookback, m=min_periods: s.shift(1).rolling(n, min_periods=m).median()
    )
    work["volume_surprise"] = work["rupee"] / baseline
    return work


def _add_overnight_gap(work: pd.DataFrame, open_time: str, close_time: str) -> pd.DataFrame:
    """Log gap from the previous session's last close to this session's open. Same value all day.

    The previous close is the latest close strictly before this session. That
    stays defined on a live morning, when today's 15:15 bar has not printed yet.
    """
    opens = work.loc[work["time"] == open_time, ["symbol", "date", "open"]].rename(columns={"date": "session"})
    closes = (
        work.loc[work["time"] == close_time, ["symbol", "date", "close"]]
        .sort_values(["symbol", "date"])
        .rename(columns={"date": "prev_date", "close": "prev_close"})
    )
    pieces = []
    for symbol, group in opens.groupby("symbol", sort=False):
        prev = closes.loc[closes["symbol"] == symbol, ["prev_date", "prev_close"]].sort_values("prev_date")
        ordered = group.sort_values("session").copy()
        ordered["session_ts"] = pd.to_datetime(ordered["session"])
        if prev.empty:
            mapped = ordered.copy()
            mapped["prev_close"] = np.nan
        else:
            prev = prev.copy()
            prev["prev_ts"] = pd.to_datetime(prev["prev_date"])
            mapped = pd.merge_asof(
                ordered.sort_values("session_ts"),
                prev.sort_values("prev_ts"),
                left_on="session_ts",
                right_on="prev_ts",
                direction="backward",
                allow_exact_matches=False,
            )
        pieces.append(mapped)
    gaps = pd.concat(pieces, ignore_index=True) if pieces else opens.assign(prev_close=np.nan)
    gaps["overnight_gap"] = np.log(gaps["open"] / gaps["prev_close"])
    work = work.merge(gaps[["symbol", "session", "overnight_gap"]],
                      left_on=["symbol", "date"], right_on=["symbol", "session"], how="left")
    return work.drop(columns="session")


def _add_market(work, market_df, nifty_symbol, vix_symbol, close_time) -> pd.DataFrame:
    nifty = market_df.loc[market_df["symbol"] == nifty_symbol, ["timestamp", "open", "close"]].copy()
    nifty["nifty_oc"] = np.log(nifty["close"] / nifty["open"])
    work = work.merge(nifty[["timestamp", "nifty_oc"]], on="timestamp", how="left")
    work["excess_oc"] = work["oc_0"] - work["nifty_oc"]

    vix = market_df.loc[market_df["symbol"] == vix_symbol, ["timestamp", "close"]].copy()
    vix = vix.sort_values("timestamp")
    vix["time"] = vix["timestamp"].dt.strftime("%H:%M")
    anchors = (
        vix.loc[vix["time"] == close_time, ["timestamp", "close"]]
        .rename(columns={"timestamp": "anchor_ts", "close": "anchor_close"})
        .sort_values("anchor_ts")
    )
    vix = pd.merge_asof(vix, anchors, left_on="timestamp", right_on="anchor_ts",
                        direction="backward", allow_exact_matches=False)
    vix["vix_level"] = vix["close"]
    vix["vix_change"] = np.log(vix["close"] / vix["anchor_close"])
    return work.merge(vix[["timestamp", "vix_level", "vix_change"]], on="timestamp", how="left")


def _industry_return(work: pd.DataFrame, industry: Mapping[str, str] | None) -> pd.Series:
    """Mean open-to-close of the other stocks in the same industry, at the same time."""
    if industry is None or len(industry) == 0:
        return pd.Series(np.nan, index=work.index)
    group = work["symbol"].map(industry)
    grouped = work.groupby([work["timestamp"], group], sort=False)["oc_0"]
    count = grouped.transform("count")
    total = grouped.transform("sum")
    others = (total - work["oc_0"]) / (count - 1)
    return others.where(count > 1)


def _eligible(work: pd.DataFrame, months: int) -> pd.Series:
    first = work.groupby("symbol", sort=False)["timestamp"].transform("min")
    return work["timestamp"] >= first + pd.DateOffset(months=months)


def _mask_demerger_lookback(work, demergers, lags, vol_windows) -> pd.DataFrame:
    """Drop values whose inputs include the unadjusted demerger jump.

    The jump is the gap into the demerger morning. The gap itself is removed that day.
    A lagged return or a volatility window is removed while its oldest bar is still
    from before the demerger.
    """
    by_symbol: dict[str, list] = {}
    for item in demergers:
        by_symbol.setdefault(item["symbol"], []).append(pd.Timestamp(item["date"]).date())

    pieces = []
    for symbol, group in work.groupby("symbol", sort=False):
        group = group.copy()
        dates = group["date"].to_numpy()
        for demerger in by_symbol.get(symbol, []):
            group.loc[group["date"] == demerger, "overnight_gap"] = np.nan
            for lag in lags:
                if lag == 0:
                    continue
                straddles = np.zeros(len(group), dtype=bool)
                straddles[lag:] = (dates[lag:] >= demerger) & (dates[:-lag] < demerger)
                group.iloc[np.flatnonzero(straddles), group.columns.get_loc(f"oc_{lag}")] = np.nan
            for window in vol_windows:
                straddles = np.zeros(len(group), dtype=bool)
                back = window - 1
                straddles[back:] = (dates[back:] >= demerger) & (dates[:-back] < demerger)
                group.iloc[np.flatnonzero(straddles), group.columns.get_loc(f"vol_{window}")] = np.nan
        pieces.append(group)
    return pd.concat(pieces, ignore_index=True)
