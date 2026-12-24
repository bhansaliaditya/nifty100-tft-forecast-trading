import pandas as pd
import pytest
import requests

from trading.config import load_config
from trading.data import universe as universe_mod
from trading.data.universe import UNIVERSE_COLUMNS, UniverseError, build_universe, get_universe

MARKET_CONTEXT = {"nifty50": "NSE_INDEX|Nifty 50", "india_vix": "NSE_INDEX|India VIX"}


def make_constituents(rows=None):
    rows = rows or [
        ("Reliance Industries Ltd.", "Oil Gas", "RELIANCE", "EQ", "INE002A01018"),
        ("Infosys Ltd.", "IT", "INFY", "EQ", "INE009A01021"),
    ]
    return pd.DataFrame(rows, columns=["Company Name", "Industry", "Symbol", "Series", "ISIN Code"])


def make_instruments():
    return [
        {"segment": "NSE_EQ", "instrument_type": "EQ", "isin": "INE002A01018",
         "instrument_key": "NSE_EQ|INE002A01018", "trading_symbol": "RELIANCE"},
        {"segment": "NSE_EQ", "instrument_type": "EQ", "isin": "INE009A01021",
         "instrument_key": "NSE_EQ|INE009A01021", "trading_symbol": "INFY"},
        {"segment": "NSE_EQ", "instrument_type": "BE", "isin": "INE999Z01010",
         "instrument_key": "NSE_EQ|INE999Z01010", "trading_symbol": "OTHER"},
        {"segment": "NSE_FO", "instrument_type": "FUT", "isin": "INE002A01018",
         "instrument_key": "NSE_FO|12345", "trading_symbol": "RELIANCE FUT"},
        {"segment": "NSE_INDEX", "instrument_type": "INDEX", "name": "Nifty 50",
         "instrument_key": "NSE_INDEX|Nifty 50"},
        {"segment": "NSE_INDEX", "instrument_type": "INDEX", "name": "India VIX",
         "instrument_key": "NSE_INDEX|India VIX"},
    ]


def test_maps_stocks_by_isin_and_appends_indexes():
    result = build_universe(make_constituents(), make_instruments(), MARKET_CONTEXT, expected_size=2)

    assert list(result.columns) == UNIVERSE_COLUMNS
    stocks = result[result["kind"] == "stock"].set_index("symbol")
    assert stocks.loc["RELIANCE", "instrument_key"] == "NSE_EQ|INE002A01018"
    assert stocks.loc["INFY", "instrument_key"] == "NSE_EQ|INE009A01021"

    indexes = result[result["kind"] == "index"].set_index("symbol")
    assert indexes.loc["NIFTY50", "instrument_key"] == "NSE_INDEX|Nifty 50"
    assert indexes.loc["INDIA_VIX", "instrument_key"] == "NSE_INDEX|India VIX"
    assert len(result) == 4


def test_ignores_non_equity_segments_when_mapping():
    result = build_universe(make_constituents(), make_instruments(), MARKET_CONTEXT, expected_size=2)
    assert not result["instrument_key"].str.startswith("NSE_FO").any()


def test_strips_whitespace_in_symbols_and_isins():
    constituents = make_constituents([
        ("Reliance", "Oil Gas", " RELIANCE ", "EQ ", " INE002A01018"),
        ("Infosys", "IT", "INFY", "EQ", "INE009A01021"),
    ])
    result = build_universe(constituents, make_instruments(), MARKET_CONTEXT, expected_size=2)
    assert "RELIANCE" in result["symbol"].tolist()


def test_unmapped_isin_raises():
    constituents = make_constituents([
        ("Reliance", "Oil Gas", "RELIANCE", "EQ", "INE002A01018"),
        ("Unknown", "IT", "NOPE", "EQ", "INE000X00000"),
    ])
    with pytest.raises(UniverseError, match="NOPE"):
        build_universe(constituents, make_instruments(), MARKET_CONTEXT, expected_size=2)


def test_wrong_size_raises():
    with pytest.raises(UniverseError, match="Expected 100"):
        build_universe(make_constituents(), make_instruments(), MARKET_CONTEXT, expected_size=100)


def test_duplicate_isin_raises():
    constituents = make_constituents([
        ("Reliance", "Oil Gas", "RELIANCE", "EQ", "INE002A01018"),
        ("Reliance again", "Oil Gas", "RELIANCE2", "EQ", "INE002A01018"),
    ])
    with pytest.raises(UniverseError, match="Duplicate"):
        build_universe(constituents, make_instruments(), MARKET_CONTEXT, expected_size=2)


def test_non_eq_series_raises():
    constituents = make_constituents([
        ("Reliance", "Oil Gas", "RELIANCE", "BE", "INE002A01018"),
        ("Infosys", "IT", "INFY", "EQ", "INE009A01021"),
    ])
    with pytest.raises(UniverseError, match="EQ series"):
        build_universe(constituents, make_instruments(), MARKET_CONTEXT, expected_size=2)


def test_missing_index_key_raises():
    context = {"nifty50": "NSE_INDEX|Nifty 50", "bank": "NSE_INDEX|Nifty Bank"}
    with pytest.raises(UniverseError, match="Nifty Bank"):
        build_universe(make_constituents(), make_instruments(), context, expected_size=2)


def test_missing_columns_raises():
    bad = make_constituents().drop(columns=["ISIN Code"])
    with pytest.raises(UniverseError, match="missing columns"):
        build_universe(bad, make_instruments(), MARKET_CONTEXT, expected_size=2)


def test_constituents_download_falls_back_to_second_url(monkeypatch):
    calls = []

    class FakeResponse:
        text = "Company Name,Industry,Symbol,Series,ISIN Code\nA Ltd,IT,AAA,EQ,INE000A00001\n"

        def raise_for_status(self):
            pass

    def fake_get(url, **kwargs):
        calls.append(url)
        if url == "https://first":
            raise requests.ConnectionError("down")
        return FakeResponse()

    monkeypatch.setattr(universe_mod.requests, "get", fake_get)
    df = universe_mod._download_constituents(["https://first", "https://second"])
    assert calls == ["https://first", "https://second"]
    assert df.loc[0, "Symbol"] == "AAA"


def test_constituents_download_raises_when_all_urls_fail(monkeypatch):
    def fake_get(url, **kwargs):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(universe_mod.requests, "get", fake_get)
    with pytest.raises(UniverseError, match="Could not download constituents"):
        universe_mod._download_constituents(["https://a", "https://b"])


@pytest.mark.network
def test_live_universe_has_100_stocks_and_2_indexes():
    result = get_universe(load_config())
    assert (result["kind"] == "stock").sum() == 100
    assert (result["kind"] == "index").sum() == 2
    assert result["instrument_key"].notna().all()
    assert not result["instrument_key"].duplicated().any()
    stocks = result[result["kind"] == "stock"]
    assert (stocks["instrument_key"] == "NSE_EQ|" + stocks["isin"]).all()
