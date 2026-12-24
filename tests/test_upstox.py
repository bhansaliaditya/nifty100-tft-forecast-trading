from datetime import date

import pytest
import requests

from trading.config import load_config
from trading.data import upstox
from trading.data.upstox import BAR_COLUMNS, UpstoxError, _date_chunks, candles_to_frame, fetch_candles

CANDLE = ["2026-12-04T15:15:00+05:30", 1336.5, 1341.6, 1336.5, 1341.6, 1793518, 0]


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.urls = []

    def get(self, url, **kwargs):
        self.urls.append(url)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def ok(candles):
    return FakeResponse(200, {"status": "success", "data": {"candles": candles}})


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(upstox.time, "sleep", lambda s: None)


def test_date_chunks_cover_range_without_gaps_or_overlap():
    chunks = _date_chunks(date(2022, 1, 1), date(2022, 12, 31), 90)
    assert chunks[0][0] == date(2022, 1, 1)
    assert chunks[-1][1] == date(2022, 12, 31)
    for (_, prev_end), (next_start, _) in zip(chunks, chunks[1:]):
        assert (next_start - prev_end).days == 1
    assert all((end - start).days + 1 <= 90 for start, end in chunks)


def test_date_chunks_single_day():
    assert _date_chunks(date(2026, 1, 5), date(2026, 1, 5), 90) == [(date(2026, 1, 5), date(2026, 1, 5))]


def test_candles_to_frame_types_and_timezone():
    bars = candles_to_frame([CANDLE])
    assert list(bars.columns) == BAR_COLUMNS
    assert str(bars["timestamp"].dt.tz) == "Asia/Kolkata"
    assert bars["timestamp"].iloc[0].hour == 15
    assert bars["close"].dtype == "float64"
    assert bars["volume"].dtype == "int64"


def test_candles_to_frame_empty():
    bars = candles_to_frame([])
    assert bars.empty
    assert list(bars.columns) == BAR_COLUMNS


def test_fetch_merges_chunks_sorted_and_deduplicated(config):
    newer = ["2026-12-05T09:15:00+05:30", 1, 2, 0.5, 1.5, 10, 0]
    session = FakeSession([ok([CANDLE]), ok([newer, CANDLE])])
    config["data"]["upstox"]["max_chunk_days"] = 1
    bars = fetch_candles("NSE_EQ|INE002A01018", date(2026, 12, 4), date(2026, 12, 5), config, session)

    assert len(session.urls) == 2
    assert len(bars) == 2
    assert bars["timestamp"].is_monotonic_increasing


def test_fetch_url_format(config):
    session = FakeSession([ok([])])
    fetch_candles("NSE_EQ|INE002A01018", date(2026, 1, 1), date(2026, 1, 31), config, session)
    assert session.urls[0] == (
        "https://api.upstox.com/v3/historical-candle/NSE_EQ%7CINE002A01018/hours/1/2026-01-31/2026-01-01"
    )


def test_fetch_retries_transient_errors(config):
    session = FakeSession([FakeResponse(429), requests.ConnectionError("reset"), ok([CANDLE])])
    bars = fetch_candles("K", date(2026, 12, 4), date(2026, 12, 4), config, session)
    assert len(session.urls) == 3
    assert len(bars) == 1


def test_fetch_gives_up_after_max_retries(config):
    config["data"]["upstox"]["max_retries"] = 2
    session = FakeSession([FakeResponse(503)] * 3)
    with pytest.raises(UpstoxError, match="after 3 attempts"):
        fetch_candles("K", date(2026, 12, 4), date(2026, 12, 4), config, session)


def test_fetch_does_not_retry_client_errors(config):
    session = FakeSession([FakeResponse(400, text="Invalid Instrument key")])
    with pytest.raises(UpstoxError, match="HTTP 400"):
        fetch_candles("BAD", date(2026, 12, 4), date(2026, 12, 4), config, session)
    assert len(session.urls) == 1


def test_fetch_raises_on_error_payload(config):
    session = FakeSession([FakeResponse(200, {"status": "error", "errors": [{"message": "Invalid date range"}]})])
    with pytest.raises(UpstoxError, match="Invalid date range"):
        fetch_candles("K", date(2026, 12, 4), date(2026, 12, 4), config, session)


def test_fetch_rejects_reversed_range(config):
    with pytest.raises(ValueError):
        fetch_candles("K", date(2026, 12, 5), date(2026, 12, 4), config, FakeSession([]))


@pytest.mark.network
def test_live_reliance_full_history():
    bars = fetch_candles("NSE_EQ|INE002A01018", date(2022, 1, 1), date(2026, 11, 30), load_config())
    assert bars["timestamp"].iloc[0].date() == date(2022, 1, 3)
    assert bars["timestamp"].is_unique
    assert len(bars) > 8000
