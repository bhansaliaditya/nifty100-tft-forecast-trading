import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd

from trading.config import resolve_path
from trading.data.upstox import BAR_COLUMNS, candles_to_frame

logger = logging.getLogger("trading.data.store")


def bars_path(symbol: str, config: dict[str, Any]) -> Path:
    return resolve_path(config, "bars_dir") / f"{symbol}.parquet"


def load_bars(symbol: str, config: dict[str, Any]) -> pd.DataFrame:
    """Load stored bars for a symbol, or an empty frame if none are stored yet."""
    path = bars_path(symbol, config)
    if not path.exists():
        return candles_to_frame([])
    return pd.read_parquet(path)


def save_bars(symbol: str, new_bars: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Merge `new_bars` into the stored file for `symbol` and return the merged bars.

    Bars with the same timestamp are replaced by the newer download. The file is written
    atomically so an interrupted run never leaves a half-written file.
    """
    missing = set(BAR_COLUMNS) - set(new_bars.columns)
    if missing:
        raise ValueError(f"Bars are missing columns: {sorted(missing)}")

    existing = load_bars(symbol, config)
    frames = [df for df in (existing, new_bars[BAR_COLUMNS]) if not df.empty]
    if not frames:
        return existing

    merged = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates("timestamp", keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    path = bars_path(symbol, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".parquet.tmp")
    merged.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, path)

    logger.info("%s: saved %d bars (%d new)", symbol, len(merged), len(merged) - len(existing))
    return merged
