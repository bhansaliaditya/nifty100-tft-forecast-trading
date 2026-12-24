import copy

import pytest

from trading.config import load_config
from trading.data.upstox import candles_to_frame

BAR_TIMES = ["09:15", "10:15", "11:15", "12:15", "13:15", "14:15", "15:15"]


@pytest.fixture
def config(tmp_path):
    """Real config with all paths redirected into a temp folder and no request delays."""
    cfg = copy.deepcopy(load_config())
    for key in ("data_dir", "bars_dir", "reports_dir", "models_dir", "logs_dir"):
        cfg["paths"][key] = str(tmp_path / key)
    cfg["paths"]["db_path"] = str(tmp_path / "trading.db")
    cfg["data"]["upstox"]["min_seconds_between_requests"] = 0
    return cfg


def make_bars(days, times=BAR_TIMES, price=100.0, volume=1000):
    """Flat, valid hourly bars for the given ISO dates."""
    candles = [
        [f"{d}T{t}:00+05:30", price, price + 1, price - 1, price, volume, 0]
        for d in days
        for t in times
    ]
    return candles_to_frame(candles)


@pytest.fixture
def bars_factory():
    return make_bars
