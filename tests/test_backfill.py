from datetime import date

import pandas as pd

from trading.config import resolve_path
from trading.data import backfill
from trading.data.store import load_bars

UNIVERSE = pd.DataFrame([
    {"symbol": "NIFTY50", "name": "Nifty 50", "industry": "Index", "isin": None,
     "instrument_key": "NSE_INDEX|Nifty 50", "kind": "index"},
    {"symbol": "AAA", "name": "A Ltd", "industry": "IT", "isin": "INE000A00001",
     "instrument_key": "NSE_EQ|INE000A00001", "kind": "stock"},
    {"symbol": "BAD", "name": "Bad Ltd", "industry": "IT", "isin": "INE000B00001",
     "instrument_key": "NSE_EQ|INE000B00001", "kind": "stock"},
])


def setup_fakes(monkeypatch, bars_factory, days):
    calls = []

    def fake_fetch(key, start, end, config, session=None):
        calls.append((key, start, end))
        if key.endswith("B00001"):
            raise RuntimeError("boom")
        return bars_factory([d for d in days if start <= date.fromisoformat(d) <= end])

    monkeypatch.setattr(backfill, "get_universe", lambda config: UNIVERSE.copy())
    monkeypatch.setattr(backfill, "fetch_candles", fake_fetch)
    return calls


def test_backfill_writes_bars_universe_and_report(config, bars_factory, monkeypatch):
    setup_fakes(monkeypatch, bars_factory, ["2022-01-03", "2022-01-04"])
    report = backfill.backfill_all(config, max_workers=2).set_index("symbol")

    assert len(load_bars("AAA", config)) == 14
    assert report.loc["AAA", "status"] == "ok"
    assert report.loc["NIFTY50", "status"] == "ok"
    assert report.loc["BAD", "status"] == "fail"
    assert "boom" in report.loc["BAD", "examples"]
    assert (resolve_path(config, "reports_dir") / "quality_report.csv").exists()
    assert (resolve_path(config, "data_dir") / "universe.csv").exists()


def test_rerun_only_fetches_from_last_stored_day(config, bars_factory, monkeypatch):
    setup_fakes(monkeypatch, bars_factory, ["2022-01-03", "2022-01-04"])
    backfill.backfill_all(config, max_workers=1)

    calls = setup_fakes(monkeypatch, bars_factory, ["2022-01-03", "2022-01-04"])
    backfill.backfill_all(config, max_workers=1)

    starts = {key: start for key, start, _ in calls}
    assert starts["NSE_EQ|INE000A00001"] == date(2022, 1, 4)
    assert starts["NSE_EQ|INE000B00001"] == date(2022, 1, 1)
    assert len(load_bars("AAA", config)) == 14
