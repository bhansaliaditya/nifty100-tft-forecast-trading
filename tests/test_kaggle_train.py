import json
from pathlib import Path

import pandas as pd
import pytest

from trading.eval.splits import Split
from trading.features.features import feature_columns
from trading.models.kaggle_train import _patchtst_groups, series_for_horizon, train_library_models


def _small(config):
    config["sequence"].update({"lookback": 4, "patch_length": 2})


def _book(config):
    train_days = pd.bdate_range("2024-01-02", periods=6, tz="Asia/Kolkata")
    test_days = pd.bdate_range("2024-02-01", periods=2, tz="Asia/Kolkata")
    rows = []
    for symbol in ("AAA", "BBB"):
        for day in [*train_days, *test_days]:
            row = {
                "symbol": symbol,
                "timestamp": day + pd.Timedelta(hours=10, minutes=15),
                "is_decision": True,
                "eligible": True,
            }
            for name in feature_columns(config):
                row[name] = 0.0
            for horizon in config["targets"]["horizons"]:
                row[f"target_{horizon}"] = 0.01
            rows.append(row)
    fold = Split(
        fold=0,
        train_start=train_days[0],
        train_end=test_days[0],
        test_start=test_days[0],
        test_end=test_days[-1] + pd.Timedelta(days=1),
        symbols=("AAA", "BBB"),
    )
    return pd.DataFrame(rows), fold


def test_the_holdout_is_only_the_test_month(config):
    _small(config)
    dataset, fold = _book(config)
    frame, n_windows = series_for_horizon(dataset, fold, config, "until_close")
    assert n_windows == 2
    for _, group in frame.groupby("unique_id"):
        assert (group.tail(n_windows)["real_timestamp"] >= fold.test_start).all()
        assert (group.iloc[:-n_windows]["real_timestamp"] < fold.test_start).all()


def test_library_forecasts_use_the_lightgbm_columns(config, tmp_path):
    _small(config)
    dataset, fold = _book(config)
    dest = tmp_path / "kaggle"
    dest.mkdir()
    dataset.to_parquet(dest / "panel.parquet", index=False)
    payload = {
        "lockbox_start": (fold.test_end + pd.Timedelta(days=1)).isoformat(),
        "folds": [{
            "fold": fold.fold,
            "train_start": fold.train_start.isoformat(),
            "train_end": fold.train_end.isoformat(),
            "test_start": fold.test_start.isoformat(),
            "test_end": fold.test_end.isoformat(),
            "symbols": list(fold.symbols),
        }],
    }
    (dest / "folds.json").write_text(json.dumps(payload))

    def forecaster(frame, n_windows, _config):
        rows = []
        for uid, group in frame.groupby("unique_id", sort=False):
            for _, row in group.tail(n_windows).iterrows():
                rows.append({"unique_id": uid, "ds": row["ds"], "patchtst": 0.02, "tft": -0.01})
        return pd.DataFrame(rows)

    written = train_library_models(dest, config, forecaster=forecaster)
    assert set(written) == {"patchtst", "tft"}
    for name, predictions in written.items():
        assert list(predictions.columns) == ["symbol", "timestamp", "prediction", "horizon", "fold"]
        assert predictions["timestamp"].min() >= fold.test_start
        assert predictions["timestamp"].max() < fold.test_end
        assert (Path(config["paths"]["reports_dir"]) / f"{name}_predictions.parquet").is_file()


def test_the_library_trainer_fits_only_patchtst_and_tft(config, tmp_path):
    with pytest.raises(ValueError, match="lstm"):
        train_library_models(tmp_path, config, names=("lstm",))


def test_patchtst_puts_each_clock_on_its_own_series(config):
    _small(config)
    train_days = pd.bdate_range("2024-01-02", periods=6, tz="Asia/Kolkata")
    test_days = pd.bdate_range("2024-02-01", periods=2, tz="Asia/Kolkata")
    rows = []
    for symbol in ("AAA", "BBB"):
        for day in [*train_days, *test_days]:
            for hour in (10, 11):
                row = {
                    "symbol": symbol,
                    "timestamp": day + pd.Timedelta(hours=hour, minutes=15),
                    "is_decision": True,
                    "eligible": True,
                }
                for name in feature_columns(config):
                    row[name] = 0.0
                for horizon in config["targets"]["horizons"]:
                    row[f"target_{horizon}"] = 0.01
                rows.append(row)
    fold = Split(
        fold=0,
        train_start=train_days[0],
        train_end=test_days[0],
        test_start=test_days[0],
        test_end=test_days[-1] + pd.Timedelta(days=1),
        symbols=("AAA", "BBB"),
    )
    frame, n_windows = series_for_horizon(pd.DataFrame(rows), fold, config, "until_close")
    assert n_windows == 4
    groups = _patchtst_groups(frame, n_windows, lookback=4, patch_length=2)
    assert groups
    seen = []
    for clock_frame, holdout, input_size in groups:
        assert holdout == 2
        assert input_size == 4
        for _, series in clock_frame.groupby("unique_id"):
            dates = pd.to_datetime(series["real_timestamp"]).dt.date
            assert not dates.duplicated().any()
            assert (series.tail(holdout)["real_timestamp"] >= fold.test_start).all()
            assert (series.iloc[:-holdout]["real_timestamp"] < fold.test_start).all()
            seen.append(str(series["unique_id"].iloc[0]))
    assert seen == ["AAA|10:15", "AAA|11:15", "BBB|10:15", "BBB|11:15"]


def test_tft_ignores_target_history():
    source = Path("src/trading/models/kaggle_train.py").read_text()
    assert "exclude_insample_y=True" in source


def test_the_notebook_trains_patchtst_and_tft_with_neuralforecast():
    notebook = Path("kaggle/train_dl.ipynb").read_text()
    assert "train_library_models" in notebook
    assert "neuralforecast" in notebook
    assert "train_from_export" not in notebook
    assert "mamba" not in notebook
