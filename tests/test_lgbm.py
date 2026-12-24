from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading.eval.splits import walk_forward_splits
from trading.features.features import feature_columns
from trading.models.baseline import assemble_dataset, fold_frames, run_baseline
from trading.models.lgbm import LightGBMModel

BAR_TIMES = ["09:15", "10:15", "11:15", "12:15", "13:15", "14:15", "15:15"]


def _shrink(config, trees=20):
    config["lightgbm"].update({
        "n_estimators": trees,
        "min_child_samples": 5,
        "num_leaves": 8,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
    })


def _signal_frame(config, rows=80):
    """One stock, one feature that is the target, and small noise in the other columns."""
    rng = np.random.default_rng(0)
    signal = rng.normal(size=rows)
    stamps = pd.date_range("2024-06-03 10:15", periods=rows, freq="h", tz="Asia/Kolkata")
    frame = pd.DataFrame({"symbol": "AAA", "timestamp": stamps, "oc_0": signal})
    for name in feature_columns(config):
        if name == "oc_0":
            continue
        frame[name] = rng.normal(scale=0.01, size=rows)
    for horizon in config["targets"]["horizons"]:
        frame[f"target_{horizon}"] = signal
    return frame


def test_lightgbm_learns_the_signal_and_reloads(config, tmp_path):
    _shrink(config)
    frame = _signal_frame(config)
    model = LightGBMModel("until_close", config)
    model.fit(frame.iloc[:60])

    assert model.feature_names == feature_columns(config)
    assert all(not name.startswith("target_") for name in model.feature_names)

    held_out = frame.iloc[60:]
    predicted = model.predict(held_out.drop(columns=[c for c in held_out.columns if c.startswith("target_")]))
    correlation = np.corrcoef(predicted["prediction"], held_out["oc_0"])[0, 1]
    assert correlation > 0.7

    path = tmp_path / "until_close.txt"
    model.save(path)
    restored = LightGBMModel("until_close", config)
    restored.load(path)
    again = restored.predict(held_out)
    assert again["prediction"].to_numpy() == pytest.approx(predicted["prediction"].to_numpy())

    other = LightGBMModel("next_3h", config)
    with pytest.raises(ValueError, match="until_close"):
        other.load(path)


def test_predict_and_save_require_a_fitted_model(config):
    model = LightGBMModel("until_close", config)
    with pytest.raises(ValueError, match="before predicting"):
        model.predict(_signal_frame(config))
    with pytest.raises(ValueError, match="before saving"):
        model.save("unused.txt")


def test_fold_rows_stay_inside_their_window(config):
    _shrink(config, trees=5)
    config["evaluation"]["train_months"] = 1
    config["evaluation"]["lockbox_months"] = 1
    config["eligibility"]["min_history_months"] = 1
    bars, dataset = _toy_book(config)
    folds = walk_forward_splits(bars, config).folds
    checked = 0
    for fold in folds:
        train, test = fold_frames(dataset, fold, config, "until_close")
        if train.empty or test.empty:
            continue
        checked += 1
        assert train["timestamp"].max() < fold.test_start
        assert test["timestamp"].min() >= fold.test_start
        assert test["timestamp"].max() < fold.test_end
        assert set(train["symbol"]) <= set(fold.symbols)
        assert set(test["symbol"]) <= set(fold.symbols)
        train_keys = set(zip(train["symbol"], train["timestamp"]))
        test_keys = set(zip(test["symbol"], test["timestamp"]))
        assert train_keys.isdisjoint(test_keys)
    assert checked > 0


def test_walk_forward_scores_only_the_test_months(config):
    _shrink(config, trees=5)
    config["evaluation"]["train_months"] = 1
    config["evaluation"]["lockbox_months"] = 1
    config["eligibility"]["min_history_months"] = 1
    bars, dataset = _toy_book(config)
    report = run_baseline(bars, config, dataset=dataset)

    assert set(report.predictions["horizon"]) == set(config["targets"]["horizons"])
    for row in report.metrics.itertuples(index=False):
        window = report.predictions[
            (report.predictions["fold"] == row.fold) & (report.predictions["horizon"] == row.horizon)
        ]
        assert window["timestamp"].min() >= row.test_start
        assert window["timestamp"].max() < row.test_end
        assert row.n_trades > 0

    assert (Path(config["paths"]["reports_dir"]) / "lightgbm_baseline.csv").is_file()


def test_assemble_requires_the_market_context(config):
    stamps = pd.date_range("2024-01-02 10:15", periods=2, freq="h", tz="Asia/Kolkata")
    bars = pd.DataFrame({
        "symbol": ["AAA", "AAA"],
        "timestamp": stamps,
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.0,
        "volume": 1000,
    })
    with pytest.raises(ValueError, match="market context"):
        assemble_dataset(bars, config)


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
                row = {"symbol": symbol, "timestamp": stamp, "eligible": True,
                       "is_decision": clock in decisions}
                for name in names:
                    row[name] = signal if name == "oc_0" else 0.0
                for horizon in config["targets"]["horizons"]:
                    row[f"target_{horizon}"] = signal
                feature_rows.append(row)
    return pd.DataFrame(bar_rows), pd.DataFrame(feature_rows)
