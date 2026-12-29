"""Read dashboard tables from live files or from the committed public snapshot.

Live mode uses `data/reports`, `data/trading.db`, and `data/bars` when they
exist. Public mode, and any machine without those files, uses `dashboard/demo`.
Importing this module does not train a model and does not open Streamlit.
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from trading.config import PROJECT_ROOT, load_config, resolve_path
from trading.dashboard.auth import public_mode
from trading.eval.backtest import predictions_to_positions
from trading.models.champion import active_model_name

DEMO_DIR = PROJECT_ROOT / "dashboard" / "demo"
HORIZONS = ("until_close",)
MODELS = ("lightgbm", "patchtst", "tft")


@dataclass
class DashboardData:
    mode: str
    source: str
    leaderboard: pd.DataFrame
    windows: pd.DataFrame
    noise: pd.DataFrame
    champion: dict[str, Any]
    lockbox: pd.DataFrame
    comparison: pd.DataFrame
    equity: pd.DataFrame
    nifty: pd.DataFrame
    signals: pd.DataFrame
    picks: pd.DataFrame
    bands: dict[str, float]
    positions: pd.DataFrame
    orders: pd.DataFrame
    trades: pd.DataFrame
    daily_pnl: pd.DataFrame
    retrains: pd.DataFrame
    registry: pd.DataFrame
    health: pd.DataFrame
    hour_runs: pd.DataFrame
    coverage: pd.DataFrame
    quality: pd.DataFrame
    notes: dict[str, Any] = field(default_factory=dict)


def load_dashboard(
    config: dict[str, Any] | None = None,
    public: bool | None = None,
    demo_dir: Path | None = None,
) -> DashboardData:
    """Load every table the seven dashboard pages need."""
    cfg = config if config is not None else _safe_config()
    demo = Path(demo_dir) if demo_dir is not None else DEMO_DIR
    use_public = public_mode() if public is None else public
    live_reports = resolve_path(cfg, "reports_dir") if cfg else PROJECT_ROOT / "data" / "reports"
    source = "demo" if use_public or not (live_reports / "leaderboard.csv").is_file() else "live"
    root = demo if source == "demo" else live_reports

    leaderboard = _read_csv(_pick(root / "leaderboard.csv", demo / "leaderboard.csv"))
    windows = _read_csv(_pick(root / "leaderboard_windows.csv", demo / "leaderboard_windows.csv"))
    noise = _read_csv(_pick(root / "leaderboard_noise.csv", demo / "leaderboard_noise.csv"))
    champion = _read_json(_pick(root / "champion_v1.json", demo / "champion_v1.json"))
    lockbox = _read_csv(_pick(root / "champion_v1_lockbox.csv", demo / "champion_v1_lockbox.csv"))
    comparison = _read_csv(_pick(root / "lockbox_champion_challenger.csv", demo / "lockbox_champion_challenger.csv"))
    equity = _read_csv(_pick(demo / "equity_curves.csv", root / "equity_curves.csv"))
    if equity.empty and not windows.empty:
        capital = float((cfg or {}).get("portfolio", {}).get("capital", 100000))
        equity = equity_from_windows(windows, capital)
    nifty = _read_csv(_pick(demo / "nifty_buyhold.csv", root / "nifty_buyhold.csv"))
    bands_raw = _read_json(_pick(demo / "residual_bands.json", root / "residual_bands.json"))
    notes = _read_json(_pick(demo / "snapshot_notes.json", root / "snapshot_notes.json"))

    champion_name = None
    if isinstance(champion, dict) and champion.get("model"):
        champion_name = str(champion["model"])
    elif cfg is not None:
        champion_name = active_model_name(cfg)

    if source == "live" and cfg is not None:
        tables = _live_tables(cfg, champion_name)
    else:
        tables = _demo_tables(demo, cfg, champion_name)

    bands = {}
    if isinstance(bands_raw, dict):
        bands = {str(key): float(value) for key, value in bands_raw.items() if _is_number(value)}

    return DashboardData(
        mode="public" if use_public else "private",
        source=source,
        leaderboard=leaderboard,
        windows=windows,
        noise=noise,
        champion=champion,
        lockbox=lockbox,
        comparison=comparison,
        equity=equity,
        nifty=nifty,
        bands=bands,
        notes=notes if isinstance(notes, dict) else {},
        **tables,
    )


def latest_ranking(signals: pd.DataFrame, horizon: str, bands: dict[str, float] | None = None) -> pd.DataFrame:
    """Rank the latest decision for one horizon and attach a residual band."""
    empty = pd.DataFrame(
        columns=["rank", "symbol", "timestamp", "prediction", "low", "high", "last_close", "implied_price"]
    )
    if signals.empty:
        return empty
    work = signals.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    if "horizon" in work.columns:
        work = work.loc[work["horizon"] == horizon]
    if work.empty:
        return empty
    latest = work["timestamp"].max()
    ranked = (
        work.loc[work["timestamp"] == latest]
        .sort_values(["prediction", "symbol"], ascending=[False, True])
        .reset_index(drop=True)
    )
    ranked.insert(0, "rank", ranked.index + 1)
    width = float((bands or {}).get(horizon, 0.0) or 0.0)
    ranked["low"] = ranked["prediction"] - 1.96 * width
    ranked["high"] = ranked["prediction"] + 1.96 * width
    if "last_close" in ranked.columns:
        ranked["implied_price"] = ranked["last_close"] * ranked["prediction"].map(
            lambda value: math.exp(float(value)) if pd.notna(value) else float("nan")
        )
    return ranked


def top_and_bottom(ranked: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Keep the highest and lowest `n` names from an already ranked table."""
    if ranked.empty or n < 1:
        return ranked
    if len(ranked) <= 2 * n:
        return ranked.reset_index(drop=True)
    return pd.concat([ranked.head(n), ranked.tail(n)], ignore_index=True)


def picks_from_signals(
    signals: pd.DataFrame,
    config: dict[str, Any],
    model: str | None = None,
) -> pd.DataFrame:
    """Apply the same long/short rule the backtester uses, one horizon at a time."""
    empty = pd.DataFrame(columns=["symbol", "timestamp", "horizon", "side", "weight", "prediction"])
    if signals.empty:
        return empty
    work = signals.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    latest = work["timestamp"].max()
    current = work.loc[work["timestamp"] == latest]
    model_name = model if model is not None else active_model_name(config)
    frames = []
    for horizon, group in current.groupby("horizon", sort=False):
        book = predictions_to_positions(
            group[["symbol", "timestamp", "prediction"]],
            config,
            horizon=str(horizon),
            model=model_name,
        )
        if book.empty:
            continue
        merged = book.merge(group[["symbol", "timestamp", "prediction"]], on=["symbol", "timestamp"], how="left")
        merged["horizon"] = horizon
        frames.append(merged)
    if not frames:
        return empty
    return pd.concat(frames, ignore_index=True)


def equity_from_windows(windows: pd.DataFrame, capital: float) -> pd.DataFrame:
    """Turn monthly window P&L into a cumulative equity curve."""
    if windows.empty:
        return pd.DataFrame(columns=["date", "model", "horizon", "pnl", "equity"])
    work = windows.copy()
    work["date"] = pd.to_datetime(work["test_start"], utc=True).dt.tz_convert("Asia/Kolkata").dt.date
    rows = []
    for (model, horizon), group in work.groupby(["model", "horizon"], sort=False):
        equity = capital
        for row in group.sort_values("date").itertuples(index=False):
            equity += float(row.pnl)
            rows.append({
                "date": str(row.date),
                "model": model,
                "horizon": horizon,
                "pnl": float(row.pnl),
                "equity": equity,
            })
    both = work.groupby(["model", "date"], as_index=False)["pnl"].sum()
    for model, group in both.groupby("model", sort=False):
        equity = capital
        for row in group.sort_values("date").itertuples(index=False):
            equity += float(row.pnl)
            rows.append({
                "date": str(row.date),
                "model": model,
                "horizon": "both",
                "pnl": float(row.pnl),
                "equity": equity,
            })
    return pd.DataFrame(rows)


def summarize_health_detail(detail: str | None) -> dict[str, Any]:
    """Shrink a health JSON blob to counts the page can show."""
    empty = {"n_fetch_errors": 0, "sample_errors": [], "missing_weights": [], "champion": None}
    if not detail:
        return empty
    try:
        parsed = json.loads(detail)
    except json.JSONDecodeError:
        return {**empty, "sample_errors": [str(detail)[:200]]}
    if not isinstance(parsed, dict):
        return empty
    if "n_fetch_errors" in parsed:
        return {
            "n_fetch_errors": int(parsed.get("n_fetch_errors") or 0),
            "sample_errors": parsed.get("sample_errors") or [],
            "missing_weights": parsed.get("missing_weights") or [],
            "champion": parsed.get("champion"),
        }
    errors = parsed.get("fetch_errors") or {}
    if isinstance(errors, list):
        items = [(str(i), str(item)) for i, item in enumerate(errors)]
    elif isinstance(errors, dict):
        items = [(str(key), str(value)) for key, value in errors.items()]
    else:
        items = []
    return {
        "n_fetch_errors": len(items),
        "sample_errors": items[:5],
        "missing_weights": parsed.get("missing_weights") or [],
        "champion": parsed.get("champion"),
    }


def bar_coverage(config: dict[str, Any]) -> pd.DataFrame:
    """Last stored bar and row count for every parquet file."""
    bars_dir = resolve_path(config, "bars_dir")
    columns = ["symbol", "rows", "first_bar", "last_bar", "last_session_bars", "expected_session_bars"]
    if not bars_dir.is_dir():
        return pd.DataFrame(columns=columns)
    expected = len(config["market"]["bar_times"])
    rows = []
    for path in sorted(bars_dir.glob("*.parquet")):
        frame = pd.read_parquet(path, columns=["timestamp"])
        if frame.empty:
            rows.append({
                "symbol": path.stem,
                "rows": 0,
                "first_bar": None,
                "last_bar": None,
                "last_session_bars": 0,
                "expected_session_bars": expected,
            })
            continue
        stamps = pd.to_datetime(frame["timestamp"])
        last = stamps.max()
        last_session_bars = int((stamps.dt.date == last.date()).sum())
        rows.append({
            "symbol": path.stem,
            "rows": int(len(frame)),
            "first_bar": stamps.min().isoformat(),
            "last_bar": last.isoformat(),
            "last_session_bars": last_session_bars,
            "expected_session_bars": expected,
        })
    return pd.DataFrame(rows)


def _live_tables(config: dict[str, Any], champion_name: str | None = None) -> dict[str, pd.DataFrame]:
    db_path = resolve_path(config, "db_path")
    signals = _sqlite(db_path, "SELECT * FROM signals ORDER BY timestamp, horizon, symbol")
    if not signals.empty:
        signals["timestamp"] = pd.to_datetime(signals["timestamp"])
        signals = signals.merge(_last_closes(config, signals), on=["symbol", "timestamp"], how="left")
    picks = picks_from_signals(signals, config, model=champion_name) if not signals.empty else pd.DataFrame()
    positions = _sqlite(db_path, "SELECT * FROM positions ORDER BY id")
    retrains = _sqlite(db_path, "SELECT * FROM retrain_decisions ORDER BY decided_at")
    if retrains.empty:
        decision = resolve_path(config, "reports_dir") / "retrain_decision.json"
        payload = _read_json(decision)
        retrains = pd.DataFrame([payload]) if payload else pd.DataFrame()
    quality = _read_csv(resolve_path(config, "reports_dir") / "quality_report.csv")
    return {
        "signals": signals,
        "picks": picks,
        "positions": positions,
        "orders": _sqlite(db_path, "SELECT * FROM orders ORDER BY id"),
        "trades": _closed_trades(positions),
        "daily_pnl": _sqlite(db_path, "SELECT * FROM daily_pnl ORDER BY session"),
        "retrains": retrains,
        "registry": _sqlite(db_path, "SELECT * FROM model_registry ORDER BY version"),
        "health": _sqlite(db_path, "SELECT * FROM health ORDER BY checked_at"),
        "hour_runs": _sqlite(db_path, "SELECT * FROM hour_runs ORDER BY bar_time"),
        "coverage": bar_coverage(config),
        "quality": quality,
    }


def _demo_tables(
    demo: Path,
    config: dict[str, Any] | None,
    champion_name: str | None,
) -> dict[str, pd.DataFrame]:
    signals = _read_csv(demo / "live_signals.csv")
    picks = _read_csv(demo / "live_picks.csv")
    if config is not None and not signals.empty:
        computed = picks_from_signals(signals, config, model=champion_name)
        if not computed.empty:
            picks = computed
    return {
        "signals": signals,
        "picks": picks,
        "positions": _read_csv(demo / "positions.csv"),
        "orders": _read_csv(demo / "orders.csv"),
        "trades": _read_csv(demo / "trades.csv"),
        "daily_pnl": _read_csv(demo / "daily_pnl.csv"),
        "retrains": _read_csv(demo / "retrain_decisions.csv"),
        "registry": _read_csv(demo / "model_registry.csv"),
        "health": _read_csv(demo / "health.csv"),
        "hour_runs": _read_csv(demo / "hour_runs.csv"),
        "coverage": _read_csv(demo / "bar_coverage.csv"),
        "quality": _read_csv(demo / "quality_report.csv"),
    }


def _last_closes(config: dict[str, Any], signals: pd.DataFrame) -> pd.DataFrame:
    bars_dir = resolve_path(config, "bars_dir")
    wanted = pd.to_datetime(signals["timestamp"])
    rows = []
    for symbol in sorted(signals["symbol"].unique()):
        path = bars_dir / f"{symbol}.parquet"
        if not path.is_file():
            continue
        bars = pd.read_parquet(path, columns=["timestamp", "close"])
        bars["timestamp"] = pd.to_datetime(bars["timestamp"])
        matched = bars.loc[bars["timestamp"].isin(wanted)]
        for row in matched.itertuples(index=False):
            rows.append({"symbol": symbol, "timestamp": row.timestamp, "last_close": float(row.close)})
    if not rows:
        return pd.DataFrame(columns=["symbol", "timestamp", "last_close"])
    out = pd.DataFrame(rows)
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    return out.drop_duplicates(["symbol", "timestamp"])


def _closed_trades(positions: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "symbol", "horizon", "decision_time", "side", "entry_time", "exit_time",
        "entry_price", "exit_price", "notional", "gross_pnl", "cost", "net_pnl",
    ]
    if positions.empty or "status" not in positions.columns:
        return pd.DataFrame(columns=columns)
    closed = positions.loc[positions["status"] == "closed"].copy()
    if closed.empty:
        return pd.DataFrame(columns=columns)
    records = []
    for row in closed.itertuples(index=False):
        quantity = float(row.quantity)
        entry = float(row.entry_price)
        exit_ = float(row.exit_price)
        direction = 1.0 if row.side == "long" else -1.0
        gross = direction * quantity * (exit_ - entry)
        cost = float(row.entry_cost) + float(row.exit_cost)
        records.append({
            "symbol": row.symbol,
            "horizon": row.horizon,
            "decision_time": row.decision_time,
            "side": row.side,
            "entry_time": row.entry_time,
            "exit_time": row.exit_time,
            "entry_price": entry,
            "exit_price": exit_,
            "notional": float(row.notional),
            "gross_pnl": gross,
            "cost": cost,
            "net_pnl": gross - cost,
        })
    return pd.DataFrame(records)


def _sqlite(path: Path, query: str) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    try:
        with sqlite3.connect(path) as db:
            tables = {
                row[0]
                for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            table = query.split(" FROM ", 1)[1].split()[0]
            if table not in tables:
                return pd.DataFrame()
            return pd.read_sql_query(query, db)
    except (sqlite3.Error, IndexError):
        return pd.DataFrame()


def _read_csv(path: Path | None) -> pd.DataFrame:
    if path is None or not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


def _read_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    with path.open() as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else {}


def _pick(*paths: Path) -> Path | None:
    for path in paths:
        if path.is_file():
            return path
    return None


def _safe_config() -> dict[str, Any] | None:
    try:
        return load_config()
    except Exception:
        return None


def _is_number(value: Any) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False
