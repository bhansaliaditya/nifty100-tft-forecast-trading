import logging
import threading
import time
from datetime import date, timedelta
from typing import Any
from urllib.parse import quote

import pandas as pd
import requests

logger = logging.getLogger("trading.data.upstox")

IST = "Asia/Kolkata"
BAR_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume", "oi"]
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class UpstoxError(RuntimeError):
    pass


class _Throttle:
    """Keeps at least `min_interval` seconds between consecutive requests, across threads."""

    def __init__(self, min_interval: float):
        self.min_interval = min_interval
        self._last = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            delay = self._last + self.min_interval - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._last = time.monotonic()


_throttles: dict[float, _Throttle] = {}


def _get_throttle(min_interval: float) -> _Throttle:
    if min_interval not in _throttles:
        _throttles[min_interval] = _Throttle(min_interval)
    return _throttles[min_interval]


def fetch_intraday_candles(
    instrument_key: str,
    config: dict[str, Any],
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Download today's hourly candles from the intraday endpoint.

    The historical endpoint never includes the current session. Returns bars
    sorted by IST timestamp, or an empty frame when the session has not opened.
    """
    upstox_cfg = config["data"]["upstox"]
    session = session or requests.Session()
    url = (
        f"{upstox_cfg['base_url']}/historical-candle/intraday/{quote(instrument_key, safe='')}/"
        f"{upstox_cfg['candle_unit']}/{upstox_cfg['candle_interval']}"
    )
    candles = _get_candles(url, upstox_cfg, session)
    if not candles:
        logger.info("%s: no intraday candles", instrument_key)
        return _empty_bars()
    bars = candles_to_frame(candles)
    bars = bars.drop_duplicates("timestamp", keep="last").sort_values("timestamp").reset_index(drop=True)
    logger.info("%s: %d intraday bars from %s to %s", instrument_key, len(bars),
                bars["timestamp"].iloc[0], bars["timestamp"].iloc[-1])
    return bars


def fetch_candles(
    instrument_key: str,
    start: date,
    end: date,
    config: dict[str, Any],
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Download historical hourly candles for one instrument between `start` and `end` (inclusive).

    Splits the range into chunks the API accepts, throttles requests, and retries transient errors.
    The historical endpoint does not include today's bars. Returns bars sorted by IST timestamp.
    """
    if start > end:
        raise ValueError(f"start {start} is after end {end}")

    upstox_cfg = config["data"]["upstox"]
    session = session or requests.Session()
    frames = []
    for chunk_start, chunk_end in _date_chunks(start, end, upstox_cfg["max_chunk_days"]):
        url = (
            f"{upstox_cfg['base_url']}/historical-candle/{quote(instrument_key, safe='')}/"
            f"{upstox_cfg['candle_unit']}/{upstox_cfg['candle_interval']}/"
            f"{chunk_end.isoformat()}/{chunk_start.isoformat()}"
        )
        candles = _get_candles(url, upstox_cfg, session)
        if candles:
            frames.append(candles_to_frame(candles))

    if not frames:
        logger.info("%s: no candles between %s and %s", instrument_key, start, end)
        return _empty_bars()

    bars = pd.concat(frames, ignore_index=True)
    bars = bars.drop_duplicates("timestamp", keep="last").sort_values("timestamp").reset_index(drop=True)
    logger.info("%s: %d bars from %s to %s", instrument_key, len(bars),
                bars["timestamp"].iloc[0], bars["timestamp"].iloc[-1])
    return bars


def candles_to_frame(candles: list[list[Any]]) -> pd.DataFrame:
    """Convert Upstox candle arrays [time, open, high, low, close, volume, oi] to a typed DataFrame."""
    bars = pd.DataFrame(candles, columns=BAR_COLUMNS)
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True).dt.tz_convert(IST)
    bars[["open", "high", "low", "close"]] = bars[["open", "high", "low", "close"]].astype("float64")
    bars[["volume", "oi"]] = bars[["volume", "oi"]].astype("int64")
    return bars


def _date_chunks(start: date, end: date, max_days: int) -> list[tuple[date, date]]:
    chunks = []
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(chunk_start + timedelta(days=max_days - 1), end)
        chunks.append((chunk_start, chunk_end))
        chunk_start = chunk_end + timedelta(days=1)
    return chunks


def _get_candles(url: str, upstox_cfg: dict[str, Any], session: requests.Session) -> list[list[Any]]:
    throttle = _get_throttle(upstox_cfg["min_seconds_between_requests"])
    max_retries = upstox_cfg["max_retries"]

    for attempt in range(max_retries + 1):
        throttle.wait()
        try:
            response = session.get(url, headers={"Accept": "application/json"},
                                   timeout=upstox_cfg["timeout_seconds"])
        except requests.RequestException as exc:
            error = f"network error: {exc}"
        else:
            if response.status_code == 200:
                payload = response.json()
                if payload.get("status") != "success":
                    raise UpstoxError(f"Upstox returned an error for {url}: {payload.get('errors')}")
                return payload.get("data", {}).get("candles", [])
            if response.status_code not in RETRYABLE_STATUS:
                raise UpstoxError(f"Upstox HTTP {response.status_code} for {url}: {response.text[:300]}")
            error = f"HTTP {response.status_code}"

        if attempt == max_retries:
            raise UpstoxError(f"Giving up on {url} after {max_retries + 1} attempts ({error})")
        backoff = min(2 ** attempt, 30)
        logger.warning("Retrying in %ss (%s): %s", backoff, error, url)
        time.sleep(backoff)

    raise AssertionError("unreachable")


def _empty_bars() -> pd.DataFrame:
    return candles_to_frame([])
