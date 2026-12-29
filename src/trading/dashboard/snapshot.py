"""Write the committed public-demo snapshot from local reports and the paper book.

`data/` is gitignored, so Streamlit Community Cloud cannot see the live files.
This builder copies the small tables the dashboard needs into `dashboard/demo`.
It does not retrain a model and does not overwrite prediction files.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from trading.config import PROJECT_ROOT, load_config, resolve_path
from trading.dashboard.loaders import (
    DEMO_DIR,
    bar_coverage,
    equity_from_windows,
    load_dashboard,
    picks_from_signals,
)
from trading.eval.backtest import run_backtest
from trading.features.targets import make_targets

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplconfig"))


def build_snapshot(config: dict[str, Any] | None = None, demo_dir: Path | None = None) -> Path:
    """Build `dashboard/demo` from the current local artifacts."""
    cfg = config if config is not None else load_config()
    demo = Path(demo_dir) if demo_dir is not None else DEMO_DIR
    demo.mkdir(parents=True, exist_ok=True)
    reports = resolve_path(cfg, "reports_dir")

    for name in (
        "leaderboard.csv",
        "leaderboard_windows.csv",
        "leaderboard_noise.csv",
        "champion_v1.json",
        "champion_v1_lockbox.csv",
        "lockbox_champion_challenger.csv",
        "quality_report.csv",
        "leaderboard_selection.json",
    ):
        source = reports / name
        if source.is_file():
            (demo / name).write_bytes(source.read_bytes())

    windows = pd.read_csv(reports / "leaderboard_windows.csv")
    capital = float(cfg["portfolio"]["capital"])
    equity = _daily_equity(cfg, reports, capital)
    if equity.empty:
        equity = equity_from_windows(windows, capital)
    equity.to_csv(demo / "equity_curves.csv", index=False)

    nifty = _nifty_buyhold(cfg, capital)
    nifty.to_csv(demo / "nifty_buyhold.csv", index=False)

    bands = _residual_bands(cfg, reports)
    (demo / "residual_bands.json").write_text(json.dumps(bands, indent=2) + "\n")

    live = load_dashboard(cfg, public=False, demo_dir=demo)
    signals = live.signals.copy()
    if not signals.empty and "timestamp" in signals.columns:
        clocks = pd.to_datetime(signals["timestamp"]).dt.strftime("%H:%M")
        signals = signals.loc[clocks.isin(cfg["market"]["decision_times"])].copy()
        if "horizon" in signals.columns:
            signals = signals.loc[signals["horizon"].isin(cfg["targets"]["horizons"])].copy()
    signals.to_csv(demo / "live_signals.csv", index=False)
    picks = picks_from_signals(signals, cfg, model=live.champion.get("model", "tft"))
    picks.to_csv(demo / "live_picks.csv", index=False)
    live.positions.to_csv(demo / "positions.csv", index=False)
    live.orders.to_csv(demo / "orders.csv", index=False)
    live.trades.to_csv(demo / "trades.csv", index=False)
    live.daily_pnl.to_csv(demo / "daily_pnl.csv", index=False)
    retrains = live.retrains
    if retrains.empty:
        decision = reports / "retrain_decision.json"
        if decision.is_file():
            retrains = pd.DataFrame([json.loads(decision.read_text())])
    retrains.to_csv(demo / "retrain_decisions.csv", index=False)
    live.registry.to_csv(demo / "model_registry.csv", index=False)
    _health_for_demo(live.health).to_csv(demo / "health.csv", index=False)
    live.hour_runs.to_csv(demo / "hour_runs.csv", index=False)
    coverage = live.coverage if not live.coverage.empty else bar_coverage(cfg)
    coverage.to_csv(demo / "bar_coverage.csv", index=False)

    notes = {
        "built_from": "local reports, SQLite paper book, and stored bars",
        "champion": live.champion.get("model", "tft"),
        "capital": capital,
        "cost_hurdle_return": cfg["portfolio"]["cost_hurdle_return"],
        "uncertainty": "Historical residual standard deviation from walk-forward TFT errors. Saved TFT files are point forecasts.",
        "survivorship": "Universe is today's Nifty 100 list.",
    }
    (demo / "snapshot_notes.json").write_text(json.dumps(notes, indent=2) + "\n")
    _write_equity_png(equity, nifty, PROJECT_ROOT / "docs" / "equity_curve.png")
    return demo


def _daily_equity(config: dict[str, Any], reports: Path, capital: float) -> pd.DataFrame:
    bars = _load_bars(config)
    if bars.empty:
        return pd.DataFrame()
    rows = []
    for model in config["models"]:
        path = reports / f"{model}_predictions.parquet"
        if not path.is_file():
            continue
        predictions = pd.read_parquet(path)
        predictions["timestamp"] = pd.to_datetime(predictions["timestamp"])
        trades = []
        for horizon in config["targets"]["horizons"]:
            group = predictions.loc[predictions["horizon"] == horizon, ["symbol", "timestamp", "prediction"]]
            if group.empty:
                continue
            trades.append(run_backtest(group, bars, str(horizon), config, model=model))
        if not trades:
            continue
        book = pd.concat(trades, ignore_index=True)
        if book.empty:
            continue
        daily = book.groupby(book["exit_time"].dt.tz_convert("Asia/Kolkata").dt.date)["net_pnl"].sum().sort_index()
        equity = capital
        for day, pnl in daily.items():
            equity += float(pnl)
            rows.append({
                "date": str(day),
                "model": model,
                "horizon": "both",
                "pnl": float(pnl),
                "equity": equity,
            })
        for horizon, group in book.groupby("horizon"):
            daily_h = group.groupby(group["exit_time"].dt.tz_convert("Asia/Kolkata").dt.date)["net_pnl"].sum().sort_index()
            equity_h = capital
            for day, pnl in daily_h.items():
                equity_h += float(pnl)
                rows.append({
                    "date": str(day),
                    "model": model,
                    "horizon": str(horizon),
                    "pnl": float(pnl),
                    "equity": equity_h,
                })
    return pd.DataFrame(rows)


def _nifty_buyhold(config: dict[str, Any], capital: float) -> pd.DataFrame:
    path = resolve_path(config, "bars_dir") / "NIFTY50.parquet"
    if not path.is_file():
        return pd.DataFrame(columns=["date", "equity", "close"])
    nifty = pd.read_parquet(path)
    nifty["timestamp"] = pd.to_datetime(nifty["timestamp"])
    close = nifty.loc[nifty["timestamp"].dt.strftime("%H:%M") == "15:15", ["timestamp", "close"]].copy()
    close["date"] = close["timestamp"].dt.tz_convert("Asia/Kolkata").dt.date
    close = close.drop_duplicates("date").sort_values("date")
    start = pd.Timestamp("2023-02-01").date()
    close = close.loc[close["date"] >= start]
    if close.empty:
        return pd.DataFrame(columns=["date", "equity", "close"])
    first = float(close["close"].iloc[0])
    close["equity"] = capital * close["close"] / first
    close["date"] = close["date"].astype(str)
    return close[["date", "equity", "close"]].reset_index(drop=True)


def _residual_bands(config: dict[str, Any], reports: Path) -> dict[str, float]:
    path = reports / "tft_predictions.parquet"
    bars = _load_bars(config)
    if not path.is_file() or bars.empty:
        return {}
    predictions = pd.read_parquet(path)
    predictions["timestamp"] = pd.to_datetime(predictions["timestamp"])
    targets = make_targets(bars, config["targets"]["horizons"], config)
    targets["timestamp"] = pd.to_datetime(targets["timestamp"])
    bands = {}
    for horizon in config["targets"]["horizons"]:
        group = predictions.loc[predictions["horizon"] == horizon, ["symbol", "timestamp", "prediction"]]
        actual = targets[["symbol", "timestamp", f"target_{horizon}"]].rename(columns={f"target_{horizon}": "actual"})
        merged = group.merge(actual, on=["symbol", "timestamp"], how="inner").dropna()
        if merged.empty:
            continue
        residual = merged["actual"] - merged["prediction"]
        bands[str(horizon)] = float(residual.std(ddof=1))
    return bands


def _health_for_demo(health: pd.DataFrame) -> pd.DataFrame:
    """Keep health rows, but store a short summary instead of a huge error dump."""
    if health.empty:
        return pd.DataFrame(columns=["checked_at", "status", "detail"])
    from trading.dashboard.loaders import summarize_health_detail

    rows = []
    for row in health.itertuples(index=False):
        summary = summarize_health_detail(getattr(row, "detail", None))
        rows.append({
            "checked_at": row.checked_at,
            "status": row.status,
            "detail": json.dumps(summary),
        })
    return pd.DataFrame(rows)


def _load_bars(config: dict[str, Any]) -> pd.DataFrame:
    frames = []
    bars_dir = resolve_path(config, "bars_dir")
    if not bars_dir.is_dir():
        return pd.DataFrame()
    for path in sorted(bars_dir.glob("*.parquet")):
        frame = pd.read_parquet(path)
        frame["symbol"] = path.stem
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _write_equity_png(equity: pd.DataFrame, nifty: pd.DataFrame, path: Path) -> None:
    if equity.empty:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    both = equity.loc[equity["horizon"] == "both"] if "horizon" in equity.columns else equity
    for model, group in both.groupby("model"):
        ordered = group.sort_values("date")
        ax.plot(pd.to_datetime(ordered["date"]), ordered["equity"], label=str(model))
    if not nifty.empty:
        ax.plot(pd.to_datetime(nifty["date"]), nifty["equity"], label="Nifty 50 buy-and-hold", linestyle="--")
    ax.set_title("Walk-forward equity after costs")
    ax.set_ylabel("Equity (₹)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    demo = build_snapshot()
    print(demo)


if __name__ == "__main__":
    main()
