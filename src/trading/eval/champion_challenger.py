"""Lockbox champion versus the monthly walk-forward challenger.

Champion v1 is the one fit on the pre-lockbox window. The challenger is the
same model retrained at the start of each lockbox month. Each month is scored
after costs. The sequential book keeps the champion unless that month's
challenger beats it by `retrain.min_improvement`. The full lockbox still
keeps the champion unless the challenger's combined P&L is higher.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from trading.config import PROJECT_ROOT, load_config, resolve_path
from trading.eval.backtest import run_backtest
from trading.eval.leaderboard import (
    _keep_traded_horizons,
    _monthly_lockbox,
    lockbox_month_splits,
    lockbox_split,
)
from trading.eval.metrics import _trading_scores, compute_metrics
from trading.eval.splits import Split
from trading.logging_setup import setup_logging
from trading.pipelines.weekly_retrain import promotion_decision

logger = logging.getLogger("trading.eval.champion_challenger")

COMPARISON_COLUMNS = [
    "month",
    "champion_pnl",
    "challenger_pnl",
    "gap",
    "decision",
    "model_used",
    "sequential_pnl",
    "costs",
    "sharpe",
    "champion_sharpe",
    "challenger_sharpe",
    "champion_costs",
    "challenger_costs",
]


def compare_lockbox_champion_challenger(
    config: dict[str, Any],
    champion_predictions: pd.DataFrame,
    challenger_predictions: pd.DataFrame,
    bars: pd.DataFrame | None = None,
    dataset: pd.DataFrame | None = None,
    champion: str = "tft",
    write: bool = True,
    publish_docs: bool = False,
) -> dict[str, Any]:
    """Score frozen champion v1 against the monthly lockbox challenger."""
    from trading.models.baseline import _load_bars, _metric_row, assemble_dataset, fold_frames

    if bars is None:
        bars = _load_bars(config)
    if dataset is None:
        dataset = assemble_dataset(bars, config)
    if config["retrain"]["min_improvement"] is None:
        raise ValueError("retrain.min_improvement must be set before a promotion decision")

    champion_predictions = _prepare(champion_predictions, config, "champion")
    challenger_predictions = _prepare(challenger_predictions, config, "challenger")
    if _monthly_lockbox(champion_predictions):
        raise ValueError("Champion lockbox predictions must be the one-fit fold -1 file")
    if not _monthly_lockbox(challenger_predictions):
        raise ValueError("Challenger lockbox predictions must be the monthly walk-forward file")

    orig = lockbox_split(bars, config)
    months = lockbox_month_splits(bars, config)
    margin = float(config["retrain"]["min_improvement"])
    capital = float(config["portfolio"]["capital"])
    horizon = next(iter(config["targets"]["horizons"]))

    month_rows = []
    champion_metric_rows = []
    sequential_parts = []
    sequential_trades = []
    for fold in months:
        champ_fold = Split(
            fold=-1,
            train_start=orig.train_start,
            train_end=orig.train_end,
            test_start=fold.test_start,
            test_end=fold.test_end,
            symbols=orig.symbols,
        )
        champ_part = _month_slice(champion_predictions, fold)
        chall_part = _month_slice(challenger_predictions, fold)
        champ_row, champ_trades = _score_part(
            champ_part, bars, dataset, champ_fold, config, champion, horizon, fold_frames, _metric_row
        )
        chall_row, chall_trades = _score_part(
            chall_part, bars, dataset, fold, config, champion, horizon, fold_frames, _metric_row
        )
        promoted, reason = promotion_decision(float(champ_row["pnl"]), float(chall_row["pnl"]), margin)
        used = "walkforward_challenger" if promoted else "champion_v1"
        used_row = chall_row if promoted else champ_row
        used_trades = chall_trades if promoted else champ_trades
        used_pred = chall_part if promoted else champ_part
        sequential_parts.append(used_pred)
        if not used_trades.empty:
            sequential_trades.append(used_trades)
        champion_metric_rows.append(champ_row)
        month_rows.append({
            "month": pd.Timestamp(fold.test_start).strftime("%Y-%m"),
            "champion_pnl": float(champ_row["pnl"]),
            "challenger_pnl": float(chall_row["pnl"]),
            "gap": float(chall_row["pnl"]) - float(champ_row["pnl"]),
            "decision": "promote_challenger" if promoted else "keep_champion",
            "model_used": used,
            "sequential_pnl": float(used_row["pnl"]),
            "costs": float(used_row["costs"]),
            "sharpe": float(used_row["sharpe"]),
            "champion_sharpe": float(champ_row["sharpe"]),
            "challenger_sharpe": float(chall_row["sharpe"]),
            "champion_costs": float(champ_row["costs"]),
            "challenger_costs": float(chall_row["costs"]),
            "reason": reason,
            "champion_metrics": champ_row,
            "challenger_metrics": chall_row,
        })

    union = tuple(sorted(set(orig.symbols) | set().union(*[set(fold.symbols) for fold in months])))
    champ_full, champ_full_trades = _score_part(
        champion_predictions, bars, dataset, orig, config, champion, horizon, fold_frames, _metric_row
    )
    chall_fold = Split(-1, orig.train_start, orig.train_end, orig.test_start, orig.test_end, union)
    chall_full, chall_full_trades = _score_part(
        challenger_predictions, bars, dataset, chall_fold, config, champion, horizon, fold_frames, _metric_row
    )
    full_promoted, full_reason = promotion_decision(
        float(champ_full["pnl"]), float(chall_full["pnl"]), margin
    )

    sequential_predictions = pd.concat(sequential_parts, ignore_index=True)
    seq_fold = Split(-1, orig.train_start, orig.train_end, orig.test_start, orig.test_end, union)
    seq_row, seq_trades = _score_part(
        sequential_predictions, bars, dataset, seq_fold, config, champion, horizon, fold_frames, _metric_row
    )
    seq_book = _trading_scores(seq_trades, capital) if not seq_trades.empty else {
        "sharpe": float("nan"),
        "pnl": 0.0,
        "costs": 0.0,
        "n_trades": 0,
        "n_days": 0,
        "max_drawdown": 0.0,
    }

    comparison = pd.DataFrame(month_rows).loc[:, COMPARISON_COLUMNS]
    comparison = pd.concat([
        comparison,
        pd.DataFrame([{
            "month": "lockbox",
            "champion_pnl": float(champ_full["pnl"]),
            "challenger_pnl": float(chall_full["pnl"]),
            "gap": float(chall_full["pnl"]) - float(champ_full["pnl"]),
            "decision": "promote_challenger" if full_promoted else "keep_champion",
            "model_used": "sequential",
            "sequential_pnl": float(seq_row["pnl"]),
            "costs": float(seq_row["costs"]),
            "sharpe": float(seq_book["sharpe"]),
            "champion_sharpe": float(champ_full["sharpe"]),
            "challenger_sharpe": float(chall_full["sharpe"]),
            "champion_costs": float(champ_full["costs"]),
            "challenger_costs": float(chall_full["costs"]),
        }]),
    ], ignore_index=True)

    payload = {
        "champion": champion,
        "horizon": horizon,
        "margin": margin,
        "months": [
            {key: row[key] for key in COMPARISON_COLUMNS} | {"reason": row["reason"]}
            for row in month_rows
        ],
        "full_lockbox": {
            "champion": _public_metrics(champ_full),
            "challenger": _public_metrics(chall_full),
            "promoted": full_promoted,
            "reason": full_reason,
        },
        "sequential": _public_metrics(seq_row) | {"sharpe": float(seq_book["sharpe"])},
        "comparison": comparison.to_dict(orient="records"),
    }

    if write:
        _write_outputs(
            config,
            comparison,
            payload,
            pd.DataFrame(champion_metric_rows),
            sequential_predictions,
            seq_trades,
            champion_predictions,
            orig,
            champion,
            publish_docs,
        )
    logger.info(
        "lockbox champion %.2f challenger %.2f sequential %.2f; %s",
        float(champ_full["pnl"]),
        float(chall_full["pnl"]),
        float(seq_row["pnl"]),
        full_reason,
    )
    return payload


def load_lockbox_predictions(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the saved one-fit champion file and the monthly challenger file."""
    champion_path = _first_existing(_champion_candidates(config))
    challenger_path = _first_existing(_challenger_candidates(config))
    if champion_path is None:
        raise FileNotFoundError("Missing one-fit champion lockbox predictions")
    if challenger_path is None:
        raise FileNotFoundError("Missing monthly challenger lockbox predictions")
    return pd.read_parquet(champion_path), pd.read_parquet(challenger_path)


def _prepare(predictions: pd.DataFrame, config: dict[str, Any], label: str) -> pd.DataFrame:
    if predictions.empty:
        raise ValueError(f"{label} produced no lockbox predictions")
    out = predictions.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    return _keep_traded_horizons(out, config)


def _month_slice(predictions: pd.DataFrame, fold: Split) -> pd.DataFrame:
    stamps = pd.to_datetime(predictions["timestamp"])
    return predictions.loc[(stamps >= fold.test_start) & (stamps < fold.test_end)].copy()


def _score_part(
    predictions: pd.DataFrame,
    bars: pd.DataFrame,
    dataset: pd.DataFrame,
    fold: Split,
    config: dict[str, Any],
    champion: str,
    horizon: str,
    fold_frames,
    metric_row,
) -> tuple[dict[str, Any], pd.DataFrame]:
    group = predictions.drop_duplicates(["symbol", "timestamp"]).copy()
    if "horizon" in group.columns:
        group = group.loc[group["horizon"] == horizon].copy()
    _, test = fold_frames(dataset, fold, config, horizon)
    actuals = test[["symbol", "timestamp", f"target_{horizon}"]].rename(
        columns={f"target_{horizon}": "actual"}
    )
    prices = bars.loc[bars["symbol"].isin(fold.symbols)]
    trades = run_backtest(group, prices, horizon, config, model=champion)
    row = metric_row(fold, horizon, compute_metrics(group, actuals, trades, config))
    return row, trades


def _public_metrics(row: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "ic",
        "rank_ic",
        "hit_rate",
        "sharpe",
        "max_drawdown",
        "pnl",
        "costs",
        "gross_pnl",
        "n_trades",
        "n_days",
    ]
    return {key: (None if pd.isna(row[key]) else float(row[key]) if key != "n_trades" and key != "n_days" else int(row[key])) for key in keys}


def _write_outputs(
    config: dict[str, Any],
    comparison: pd.DataFrame,
    payload: dict[str, Any],
    champion_metrics: pd.DataFrame,
    sequential_predictions: pd.DataFrame,
    sequential_trades: pd.DataFrame,
    champion_predictions: pd.DataFrame,
    fold: Split,
    champion: str,
    publish_docs: bool,
) -> None:
    reports = resolve_path(config, "reports_dir")
    reports.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(reports / "lockbox_champion_challenger.csv", index=False)
    (reports / "lockbox_champion_challenger.json").write_text(json.dumps(payload, indent=2, default=str))
    champion_metrics.to_csv(reports / "champion_v1_lockbox.csv", index=False)
    champion_predictions.to_parquet(reports / "champion_v1_lockbox_predictions.parquet", index=False)
    sequential_predictions.to_parquet(reports / "lockbox_sequential_predictions.parquet", index=False)

    if publish_docs:
        docs = PROJECT_ROOT / "docs"
        docs.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(docs / "lockbox_champion_challenger.csv", index=False)
        _write_lockbox_equity(sequential_trades, float(config["portfolio"]["capital"]), docs / "lockbox_equity.png")

    selection_path = reports / "leaderboard_selection.json"
    selection = json.loads(selection_path.read_text()) if selection_path.is_file() else {}
    champion_payload = {
        "name": "champion_v1",
        "model": champion,
        "horizons": list(config["targets"]["horizons"]),
        "lockbox_start": pd.Timestamp(fold.test_start).isoformat(),
        "lockbox_end": pd.Timestamp(fold.test_end).isoformat(),
        "lockbox_pnl": float(champion_metrics["pnl"].sum()),
        "lockbox_costs": float(champion_metrics["costs"].sum()),
        "walk_forward": selection,
        "challenger_lockbox_pnl": float(payload["full_lockbox"]["challenger"]["pnl"]),
        "sequential_lockbox_pnl": float(payload["sequential"]["pnl"]),
        "sequential_lockbox_sharpe": float(payload["sequential"]["sharpe"]),
    }
    (reports / "champion_v1.json").write_text(json.dumps(champion_payload, indent=2) + "\n")


def _write_lockbox_equity(trades: pd.DataFrame, capital: float, path: Path) -> None:
    if trades.empty:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    daily = trades.groupby(trades["exit_time"].dt.tz_convert("Asia/Kolkata").dt.date)["net_pnl"].sum().sort_index()
    equity = capital + daily.cumsum()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(pd.to_datetime(equity.index.astype(str)), equity.to_numpy(), color="#1f4e79")
    ax.set_title("Sequential lockbox equity after costs")
    ax.set_ylabel("Equity (₹)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _champion_candidates(config: dict[str, Any]) -> list[Path]:
    reports = resolve_path(config, "reports_dir")
    data_dir = resolve_path(config, "data_dir")
    return [
        reports / "champion_v1_one_fit_predictions.parquet",
        data_dir / "kaggle_lockbox" / "output" / "tft_lockbox_predictions.parquet",
    ]


def _challenger_candidates(config: dict[str, Any]) -> list[Path]:
    reports = resolve_path(config, "reports_dir")
    return [
        reports / "tft_lockbox_walkforward_predictions.parquet",
        Path("/tmp/lockbox-wf-out/tft_lockbox_walkforward_predictions.parquet"),
        Path("/tmp/nifty100-lockbox-wf/output/tft_lockbox_walkforward_predictions.parquet"),
    ]


def _first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.is_file():
            return path
    return None


def main() -> None:
    config = load_config()
    setup_logging(config["logging"]["level"], resolve_path(config, "logs_dir") / "champion_challenger.log")
    champion_predictions, challenger_predictions = load_lockbox_predictions(config)
    payload = compare_lockbox_champion_challenger(
        config,
        champion_predictions,
        challenger_predictions,
        champion="tft",
        publish_docs=True,
    )
    print(pd.DataFrame(payload["comparison"]).to_string(index=False))
    print(payload["full_lockbox"]["reason"])
    print("sequential pnl", payload["sequential"]["pnl"], "sharpe", payload["sequential"]["sharpe"])


if __name__ == "__main__":
    main()
