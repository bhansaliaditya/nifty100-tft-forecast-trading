import gzip
import io
import json
import logging
from typing import Any

import pandas as pd
import requests

logger = logging.getLogger("trading.data.universe")

HTTP_HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "*/*"}
TIMEOUT_SECONDS = 30

UNIVERSE_COLUMNS = ["symbol", "name", "industry", "isin", "instrument_key", "kind"]
CONSTITUENT_COLUMNS = {
    "Company Name": "name",
    "Industry": "industry",
    "Symbol": "symbol",
    "Series": "series",
    "ISIN Code": "isin",
}


class UniverseError(RuntimeError):
    pass


def get_universe(config: dict[str, Any]) -> pd.DataFrame:
    """Return the Nifty 100 stocks plus market-context indexes, each with its Upstox instrument key.

    Columns: symbol, name, industry, isin, instrument_key, kind ("stock" or "index").
    Raises UniverseError if any stock can't be mapped or the list is the wrong size.
    """
    universe_cfg = config["universe"]
    constituents = _download_constituents(universe_cfg["constituents_urls"])
    instruments = _download_instruments(config["data"]["upstox"]["instruments_url"])
    universe = build_universe(
        constituents,
        instruments,
        market_context=universe_cfg["market_context"],
        expected_size=universe_cfg["expected_size"],
    )
    logger.info(
        "Universe ready: %d stocks + %d indexes",
        (universe["kind"] == "stock").sum(),
        (universe["kind"] == "index").sum(),
    )
    return universe


def build_universe(
    constituents: pd.DataFrame,
    instruments: list[dict[str, Any]],
    market_context: dict[str, str],
    expected_size: int,
) -> pd.DataFrame:
    """Join index constituents to Upstox instruments by ISIN and append the market-context indexes."""
    stocks = constituents.rename(columns=CONSTITUENT_COLUMNS)
    missing_cols = set(CONSTITUENT_COLUMNS.values()) - set(stocks.columns)
    if missing_cols:
        raise UniverseError(f"Constituents file is missing columns: {sorted(missing_cols)}")

    stocks = stocks.assign(
        symbol=stocks["symbol"].str.strip(),
        isin=stocks["isin"].str.strip(),
        series=stocks["series"].str.strip(),
    )

    if len(stocks) != expected_size:
        raise UniverseError(f"Expected {expected_size} constituents, got {len(stocks)}")
    if stocks["isin"].duplicated().any():
        raise UniverseError(f"Duplicate ISINs: {stocks.loc[stocks['isin'].duplicated(), 'isin'].tolist()}")
    non_eq = stocks.loc[stocks["series"] != "EQ", "symbol"].tolist()
    if non_eq:
        raise UniverseError(f"Constituents not in EQ series: {non_eq}")

    key_by_isin = {
        inst["isin"]: inst["instrument_key"]
        for inst in instruments
        if inst.get("segment") == "NSE_EQ" and inst.get("instrument_type") == "EQ" and inst.get("isin")
    }
    stocks["instrument_key"] = stocks["isin"].map(key_by_isin)
    unmapped = stocks.loc[stocks["instrument_key"].isna(), "symbol"].tolist()
    if unmapped:
        raise UniverseError(f"No Upstox instrument for: {unmapped}")
    stocks["kind"] = "stock"

    index_by_key = {
        inst["instrument_key"]: inst for inst in instruments if inst.get("segment") == "NSE_INDEX"
    }
    index_rows = []
    for alias, key in market_context.items():
        inst = index_by_key.get(key)
        if inst is None:
            raise UniverseError(f"Index key not found in Upstox instruments: {alias} -> {key}")
        index_rows.append(
            {
                "symbol": alias.upper(),
                "name": inst["name"],
                "industry": "Index",
                "isin": None,
                "instrument_key": key,
                "kind": "index",
            }
        )

    universe = pd.concat([stocks[UNIVERSE_COLUMNS], pd.DataFrame(index_rows, columns=UNIVERSE_COLUMNS)])
    return universe.sort_values(["kind", "symbol"], ascending=[False, True]).reset_index(drop=True)


def _download_constituents(urls: list[str]) -> pd.DataFrame:
    errors = []
    for url in urls:
        try:
            response = requests.get(url, headers=HTTP_HEADERS, timeout=TIMEOUT_SECONDS)
            response.raise_for_status()
            logger.info("Downloaded constituents from %s", url)
            return pd.read_csv(io.StringIO(response.text), dtype=str)
        except (requests.RequestException, pd.errors.ParserError) as exc:
            logger.warning("Constituents download failed from %s: %s", url, exc)
            errors.append(f"{url}: {exc}")
    raise UniverseError("Could not download constituents. " + " | ".join(errors))


def _download_instruments(url: str) -> list[dict[str, Any]]:
    try:
        response = requests.get(url, headers=HTTP_HEADERS, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
        instruments = json.loads(gzip.decompress(response.content))
    except (requests.RequestException, OSError, json.JSONDecodeError) as exc:
        raise UniverseError(f"Could not download Upstox instruments from {url}: {exc}") from exc
    logger.info("Downloaded %d Upstox instruments", len(instruments))
    return instruments
