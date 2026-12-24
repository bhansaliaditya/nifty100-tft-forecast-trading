"""Yahoo Finance hourly bars, used only when Upstox fails.

The live loop talks to this module through the same bar columns as Upstox.
Index symbols are mapped to Yahoo tickers; stocks use the NSE `.NS` suffix.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from trading.data.upstox import BAR_COLUMNS, candles_to_frame

logger = logging.getLogger("trading.data.yahoo")

YAHOO_CHART = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
INDEX_TICKERS = {
    "NIFTY50": "^NSEI",
    "INDIA_VIX": "^INDIAVIX",
}
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}


class YahooError(RuntimeError):
    pass


def yahoo_ticker(symbol: str) -> str:
    if symbol in INDEX_TICKERS:
        return INDEX_TICKERS[symbol]
    return f"{symbol}.NS"


def fetch_yahoo_bars(
    symbol: str,
    start: date,
    end: date,
    config: dict[str, Any],
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Download hourly bars for `symbol` between `start` and `end` (inclusive)."""
    if start > end:
        raise ValueError(f"start {start} is after end {end}")
    tz = ZoneInfo(config["project"]["timezone"])
    session = session or requests.Session()
    ticker = yahoo_ticker(symbol)
    period1 = int(datetime(start.year, start.month, start.day, tzinfo=tz).timestamp())
    period2 = int((datetime(end.year, end.month, end.day, tzinfo=tz) + timedelta(days=1)).timestamp())
    url = YAHOO_CHART.format(ticker=requests.utils.quote(ticker, safe="^"))
    try:
        response = session.get(
            url,
            params={"interval": "60m", "period1": period1, "period2": period2, "events": "div,splits"},
            headers=HTTP_HEADERS,
            timeout=config["data"]["upstox"]["timeout_seconds"],
        )
    except requests.RequestException as exc:
        raise YahooError(f"Yahoo request failed for {symbol}: {exc}") from exc
    if response.status_code != 200:
        raise YahooError(f"Yahoo HTTP {response.status_code} for {symbol}: {response.text[:300]}")
    payload = response.json()
    bars = _chart_to_bars(payload, tz, config["market"]["bar_times"])
    if bars.empty:
        logger.info("%s: Yahoo returned no hourly bars", symbol)
        return bars
    start_ts = pd.Timestamp(start, tz=tz)
    end_ts = pd.Timestamp(end, tz=tz) + pd.Timedelta(days=1)
    bars = bars.loc[(bars["timestamp"] >= start_ts) & (bars["timestamp"] < end_ts)]
    return bars.reset_index(drop=True)


def _chart_to_bars(payload: dict[str, Any], tz: ZoneInfo, bar_times: list[str]) -> pd.DataFrame:
    result = (payload.get("chart") or {}).get("result") or []
    if not result:
        error = (payload.get("chart") or {}).get("error")
        raise YahooError(f"Yahoo chart is empty: {error}")
    chart = result[0]
    stamps = chart.get("timestamp") or []
    quote = ((chart.get("indicators") or {}).get("quote") or [{}])[0]
    if not stamps:
        return candles_to_frame([])
    frame = pd.DataFrame({
        "timestamp": pd.to_datetime(stamps, unit="s", utc=True).tz_convert(tz),
        "open": quote.get("open"),
        "high": quote.get("high"),
        "low": quote.get("low"),
        "close": quote.get("close"),
        "volume": quote.get("volume"),
    })
    frame = frame.dropna(subset=["open", "high", "low", "close"])
    if frame.empty:
        return candles_to_frame([])
    frame["volume"] = frame["volume"].fillna(0).astype("int64")
    frame["oi"] = 0
    frame["clock"] = frame["timestamp"].dt.strftime("%H:%M")
    frame = frame.loc[frame["clock"].isin(bar_times)].drop(columns="clock")
    frame[["open", "high", "low", "close"]] = frame[["open", "high", "low", "close"]].astype("float64")
    frame = frame.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
    return frame.loc[:, BAR_COLUMNS].reset_index(drop=True)
