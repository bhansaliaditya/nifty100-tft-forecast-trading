from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading.eval.splits import walk_forward_splits
from trading.features.features import feature_columns
from trading.models.kaggle_data import export_kaggle_dataset, load_export
from trading.models.kaggle_train import LibraryModel
from trading.models.lgbm import LightGBMModel
from trading.models.registry import build_model
from trading.models.sequence import run_sequence, score_predictions

BAR_TIMES = ["09:15", "10:15", "11:15", "12:15", "13:15", "14:15", "15:15"]
METRIC_COLUMNS = [
    "fold", "horizon", "test_start", "test_end", "ic", "rank_ic", "hit_rate", "sharpe",
    "max_drawdown", "turnover", "pnl", "costs", "gross_pnl", "n_trades", "n_days",
]
PREDICTION_COLUMNS = ["symbol", "timestamp", "prediction", "horizon", "fold"]


def _panel(config, rows=12):
    rng = np.random.default_rng(0)
    signal = rng.normal(size=rows)
    stamps = pd.date_range("2024-06-03 10:15", periods=rows, freq="h", tz="Asia/Kolkata")
    frame = pd.DataFrame({
        "symbol": "AAA",
        "timestamp": stamps,
        "is_decision": True,
        "eligible": True,
    })
    for name in feature_columns(config):
        frame[name] = signal if name == "oc_0" else 0.0
    for horizon in config["targets"]["horizons"]:
        frame[f"target_{horizon}"] = signal
    return frame


def _toy_book(config):
    days = pd.bdate_range("2023-01-02", "2023-05-31", tz="Asia/Kolkata")
    symbols = ["AAA", "BBB", "CCC", "DDD"]
    rng = np.random.default_rng(1)
    bar_rows = []
    feature_rows = []
    decisions = set(config["market"]["decision_times"])
    names = feature_columns(config)
    for symbol in [*symbols, "NIFTY50"]:
        for day in days:
            for clock in BAR_TIMES:
                stamp = day + pd.Timedelta(hours=int(clock[:2]), minutes=int(clock[3:]))
                bar_rows.append({
                    "symbol": symbol,
                    "timestamp": stamp,
                    "open": 100.0,
                    "high": 101.0,
                    "low": 99.0,
                    "close": 100.0,
                    "volume": 1000,
                })
                if symbol == "NIFTY50":
                    continue
                signal = float(rng.normal())
                row = {
                    "symbol": symbol,
                    "timestamp": stamp,
                    "eligible": True,
                    "is_decision": clock in decisions,
                }
                for name in names:
                    row[name] = signal if name == "oc_0" else 0.0
                for horizon in config["targets"]["horizons"]:
                    row[f"target_{horizon}"] = signal if clock in decisions else np.nan
                feature_rows.append(row)
    return pd.DataFrame(bar_rows), pd.DataFrame(feature_rows)


def _toy_predictions(bars, dataset, config):
    folds = walk_forward_splits(bars, config)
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
            part["prediction"] = month.loc[part.index, "oc_0"].to_numpy()
            part["horizon"] = horizon
            part["fold"] = fold.fold
            rows.append(part)
    return pd.concat(rows, ignore_index=True).loc[:, PREDICTION_COLUMNS]


def test_predict_and_save_require_a_fitted_model(config):
    library = LibraryModel("patchtst", "until_close", config)
    with pytest.raises(ValueError, match="before predicting"):
        library.predict(_panel(config))
    with pytest.raises(ValueError, match="before saving"):
        library.save("unused")


def test_unknown_model_is_rejected(config):
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("lstm", "until_close", config)
    assert isinstance(build_model("lightgbm", "until_close", config), LightGBMModel)
    assert isinstance(build_model("patchtst", "until_close", config), LibraryModel)
    assert isinstance(build_model("tft", "until_close", config), LibraryModel)
    with pytest.raises(ValueError, match="neuralforecast"):
        run_sequence(pd.DataFrame(), config, "lstm")


def test_walk_forward_uses_the_same_costs_and_stays_inside_the_test_month(config):
    config["evaluation"]["train_months"] = 1
    config["evaluation"]["lockbox_months"] = 1
    config["eligibility"]["min_history_months"] = 1
    config["portfolio"]["cost_hurdle"] = False
    bars, dataset = _toy_book(config)
    predictions = _toy_predictions(bars, dataset, config)
    metrics = score_predictions(predictions, bars, dataset, config, name="patchtst")

    assert list(predictions.columns) == PREDICTION_COLUMNS
    assert list(metrics.columns) == METRIC_COLUMNS
    assert set(predictions["horizon"]) == set(config["targets"]["horizons"])
    for row in metrics.itertuples(index=False):
        window = predictions[(predictions["fold"] == row.fold) & (predictions["horizon"] == row.horizon)]
        assert window["timestamp"].min() >= row.test_start
        assert window["timestamp"].max() < row.test_end
    assert metrics["n_trades"].sum() > 0
    assert metrics["costs"].sum() > 0
    assert metrics["pnl"].sum() < 0
    reports = Path(config["paths"]["reports_dir"])
    assert (reports / "patchtst_baseline.csv").is_file()
    assert not (reports / "lightgbm_baseline.csv").exists()
    leaked = predictions.iloc[:1].copy()
    leaked["timestamp"] = walk_forward_splits(bars, config).lockbox_start
    with pytest.raises(ValueError, match="lockbox"):
        score_predictions(pd.concat([predictions, leaked], ignore_index=True), bars, dataset, config)


def test_export_leaves_out_the_lockbox(config, tmp_path):
    config["evaluation"]["train_months"] = 1
    config["evaluation"]["lockbox_months"] = 1
    config["eligibility"]["min_history_months"] = 1
    bars, dataset = _toy_book(config)
    dest = export_kaggle_dataset(bars, dataset, config, tmp_path / "kaggle")
    panel, folds, lockbox_start = load_export(dest)
    assert panel["timestamp"].max() < lockbox_start
    assert folds
    assert all(fold.test_end <= lockbox_start for fold in folds)

    leaked = panel.iloc[:1].copy()
    leaked["timestamp"] = lockbox_start
    pd.concat([panel, leaked], ignore_index=True).to_parquet(dest / "panel.parquet", index=False)
    with pytest.raises(ValueError, match="lockbox"):
        load_export(dest)
