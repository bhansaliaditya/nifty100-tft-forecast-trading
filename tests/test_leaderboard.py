from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading.eval.leaderboard import (
    build_leaderboard,
    export_lockbox_dataset,
    lockbox_split,
    run_champion_lockbox,
)
from trading.models.kaggle_data import export_kaggle_dataset
from trading.eval.splits import walk_forward_splits
from trading.features.features import feature_columns
from trading.models.sequence import score_predictions

BAR_TIMES = ["09:15", "10:15", "11:15", "12:15", "13:15", "14:15", "15:15"]
PREDICTION_COLUMNS = ["symbol", "timestamp", "prediction", "horizon", "fold"]


def _toy_book(config):
    days = pd.bdate_range("2023-01-02", "2023-05-31", tz="Asia/Kolkata")
    symbols = ["AAA", "BBB", "CCC", "DDD"]
    rng = np.random.default_rng(1)
    bar_rows = []
    feature_rows = []
    decisions = set(config["market"]["decision_times"])
    names = feature_columns(config)
    daily = {
        (symbol, day): float(rng.normal())
        for symbol in symbols
        for day in days
    }
    for symbol in [*symbols, "NIFTY50"]:
        for day in days:
            signal = 0.0 if symbol == "NIFTY50" else daily[(symbol, day)]
            close = 100.0 * float(np.exp(0.01 * signal))
            for clock in BAR_TIMES:
                stamp = day + pd.Timedelta(hours=int(clock[:2]), minutes=int(clock[3:]))
                bar_rows.append({
                    "symbol": symbol,
                    "timestamp": stamp,
                    "open": 100.0,
                    "high": max(100.0, close) + 1.0,
                    "low": min(100.0, close) - 1.0,
                    "close": close,
                    "volume": 1000,
                })
                if symbol == "NIFTY50":
                    continue
                row = {
                    "symbol": symbol,
                    "timestamp": stamp,
                    "eligible": True,
                    "is_decision": clock in decisions,
                }
                for name in names:
                    row[name] = signal if name == "oc_0" else 0.0
                for horizon in config["targets"]["horizons"]:
                    row[f"target_{horizon}"] = 0.01 * signal if clock in decisions else np.nan
                feature_rows.append(row)
    return pd.DataFrame(bar_rows), pd.DataFrame(feature_rows)


def _predictions(bars, dataset, config, scale, noise=0.0, seed=0):
    folds = walk_forward_splits(bars, config)
    rng = np.random.default_rng(seed)
    rows = []
    for fold in folds.folds:
        month = dataset[
            dataset["symbol"].isin(fold.symbols)
            & (dataset["timestamp"] >= fold.test_start)
            & (dataset["timestamp"] < fold.test_end)
            & dataset["is_decision"].astype(bool)
        ]
        for horizon in config["targets"]["horizons"]:
            part = month.loc[month[f"target_{horizon}"].notna(), ["symbol", "timestamp"]].copy()
            if part.empty:
                continue
            signal = month.loc[part.index, "oc_0"].to_numpy()
            part["prediction"] = scale * signal + noise * rng.normal(size=len(part))
            part["horizon"] = horizon
            part["fold"] = fold.fold
            rows.append(part)
    return pd.concat(rows, ignore_index=True).loc[:, PREDICTION_COLUMNS]


def _ready(config):
    config["evaluation"]["train_months"] = 1
    config["evaluation"]["lockbox_months"] = 1
    config["eligibility"]["min_history_months"] = 1
    config["portfolio"]["cost_hurdle"] = False
    config["lightgbm"].update({
        "n_estimators": 8,
        "min_child_samples": 5,
        "num_leaves": 8,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
    })
    return _toy_book(config)


def test_leaderboard_covers_every_model_and_horizon_and_ignores_the_lockbox(config):
    bars, dataset = _ready(config)
    predictions = {
        "lightgbm": _predictions(bars, dataset, config, 1.0),
        "patchtst": _predictions(bars, dataset, config, -1.0),
        "tft": _predictions(bars, dataset, config, 1.0, noise=1.5, seed=2),
    }
    board = build_leaderboard(config, bars=bars, dataset=dataset, predictions=predictions)

    reports = Path(config["paths"]["reports_dir"])
    assert (reports / "leaderboard.csv").is_file()
    assert set(board.summary["model"]) == {"lightgbm", "patchtst", "tft"}
    assert set(board.summary["horizon"]) == {*config["targets"]["horizons"], "both"}
    assert len(board.summary) == 3 * (len(config["targets"]["horizons"]) + 1)
    assert board.champion == "lightgbm"
    assert board.common_pnl["lightgbm"] > board.common_pnl["tft"] > board.common_pnl["patchtst"]
    lockbox_start = walk_forward_splits(bars, config).lockbox_start
    assert board.windows["test_end"].max() <= lockbox_start
    assert not board.noise.empty
    pair = board.noise[
        (board.noise["model_a"] == "lightgbm")
        & (board.noise["model_b"] == "patchtst")
        & (board.noise["horizon"] == "both")
    ].iloc[0]
    assert pair["n_windows"] > 1
    assert pair["mean_pnl_diff"] > 0

    leaked = predictions["lightgbm"].iloc[:1].copy()
    leaked["timestamp"] = lockbox_start
    with pytest.raises(ValueError, match="lockbox"):
        build_leaderboard(
            config,
            bars=bars,
            dataset=dataset,
            predictions={**predictions, "lightgbm": pd.concat([predictions["lightgbm"], leaked], ignore_index=True)},
        )


def test_identical_monthly_pnl_is_noise(config):
    bars, dataset = _ready(config)
    same = _predictions(bars, dataset, config, 1.0)
    board = build_leaderboard(
        config,
        bars=bars,
        dataset=dataset,
        predictions={"lightgbm": same, "patchtst": same.copy(), "tft": same.copy()},
    )
    both = board.noise[board.noise["horizon"] == "both"]
    assert not both.empty
    assert (~both["distinguishable"]).all()
    assert board.noise["mean_pnl_diff"].abs().max() == pytest.approx(0.0)


def test_lockbox_split_keeps_the_embargo_and_the_champion_scores_only_the_lockbox(config):
    bars, dataset = _ready(config)
    predictions = {
        "lightgbm": _predictions(bars, dataset, config, 1.0),
        "patchtst": _predictions(bars, dataset, config, -1.0),
        "tft": _predictions(bars, dataset, config, 1.0, noise=1.5, seed=2),
    }
    board = build_leaderboard(config, bars=bars, dataset=dataset, predictions=predictions)
    fold = lockbox_split(bars, config)
    walk = walk_forward_splits(bars, config)
    assert fold.test_start == walk.lockbox_start
    assert fold.test_end == walk.lockbox_end
    assert fold.train_end < fold.test_start
    assert fold.fold == -1

    predicted, metrics = run_champion_lockbox(config, board.champion, bars=bars, dataset=dataset)
    assert set(predicted["horizon"]) == set(config["targets"]["horizons"])
    assert predicted["timestamp"].min() >= fold.test_start
    assert predicted["timestamp"].max() < fold.test_end
    assert set(metrics["horizon"]) == set(config["targets"]["horizons"])
    reports = Path(config["paths"]["reports_dir"])
    assert (reports / "champion_v1.json").is_file()
    assert (reports / "champion_v1_lockbox.csv").is_file()
    saved = pd.read_csv(reports / "leaderboard.csv")
    assert list(saved["model"].unique()) == ["lightgbm", "patchtst", "tft"]


def test_library_champion_uses_the_same_lockbox_window(config):
    bars, dataset = _ready(config)
    fold = lockbox_split(bars, config)

    def forecaster(frame, n_windows, _config):
        rows = []
        for uid, group in frame.groupby("unique_id", sort=False):
            for _, row in group.tail(n_windows).iterrows():
                rows.append({"unique_id": uid, "ds": row["ds"], "tft": 0.01})
        return pd.DataFrame(rows)

    predicted, metrics = run_champion_lockbox(
        config, "tft", bars=bars, dataset=dataset, forecaster=forecaster
    )
    assert not predicted.empty
    assert predicted["timestamp"].min() >= fold.test_start
    assert predicted["timestamp"].max() < fold.test_end
    assert set(metrics["horizon"]) <= set(config["targets"]["horizons"])
    walk_forward = _predictions(bars, dataset, config, 1.0)
    scored = score_predictions(walk_forward, bars, dataset, config)
    assert scored["test_end"].max() <= fold.test_start


def test_lockbox_export_keeps_the_lockbox_and_the_walk_forward_export_does_not(config, tmp_path):
    bars, dataset = _ready(config)
    walk = export_kaggle_dataset(bars, dataset, config, tmp_path / "walk")
    locked = export_lockbox_dataset(bars, dataset, config, tmp_path / "lockbox")
    walk_panel = pd.read_parquet(walk / "panel.parquet")
    lock_panel = pd.read_parquet(locked / "panel.parquet")
    fold = lockbox_split(bars, config)
    assert walk_panel["timestamp"].max() < fold.test_start
    assert lock_panel["timestamp"].max() >= fold.test_start
    assert (locked / "lockbox.json").is_file()
