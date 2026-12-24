import numpy as np
import pandas as pd
import pytest

from trading.eval.splits import Split
from trading.models.windows import TrainScaler, make_windows, prediction_history, sequence_settings, training_history


def _frame(values):
    stamps = pd.date_range("2024-01-02 10:15", periods=len(values), freq="h", tz="Asia/Kolkata")
    return pd.DataFrame({"symbol": "AAA", "timestamp": stamps, "oc_0": values})


def test_a_window_uses_only_bars_up_to_itself():
    frame = _frame(np.arange(6, dtype=float))
    windows, _ = make_windows(frame, ["oc_0"], 3)
    assert windows[-1, :, 0].tolist() == [3, 4, 5]

    changed = frame.copy()
    changed.loc[2, "oc_0"] = 99
    again, _ = make_windows(changed, ["oc_0"], 3)
    assert again[-1, :, 0].tolist() == [3, 4, 5]
    assert again[0, :, 0].tolist() == [0, 1, 99]


def test_a_window_with_a_missing_value_is_dropped():
    values = np.arange(6, dtype=float)
    values[4] = np.nan
    _, index = make_windows(_frame(values), ["oc_0"], 3)
    # Lookback 3 can end on rows 2 and 3. Rows 4 and 5 include the missing value.
    assert len(index) == 2
    assert index["timestamp"].iloc[-1] == _frame(values)["timestamp"].iloc[3]


def test_scaler_uses_only_the_rows_it_is_fit_on():
    train = _frame(np.zeros(4))
    test = _frame(np.full(4, 10.0))
    scaler = TrainScaler()
    scaler.fit(train, ["oc_0"])
    assert scaler.mean_["oc_0"] == pytest.approx(0.0)
    assert scaler.std_["oc_0"] == pytest.approx(1.0)
    assert scaler.transform(test, ["oc_0"])["oc_0"].iloc[0] == pytest.approx(10.0)

    restored = TrainScaler.from_state(scaler.state())
    assert restored.transform(test, ["oc_0"])["oc_0"].iloc[0] == pytest.approx(10.0)


def test_training_history_stops_before_the_test_month(config):
    stamps = pd.date_range("2024-01-02 10:15", periods=4, freq="D", tz="Asia/Kolkata")
    rows = []
    for stamp in stamps:
        row = {"symbol": "AAA", "timestamp": stamp, "is_decision": True, "eligible": True}
        for horizon in config["targets"]["horizons"]:
            row[f"target_{horizon}"] = 0.01
        rows.append(row)
    dataset = pd.DataFrame(rows)
    fold = Split(
        fold=0,
        train_start=stamps[0],
        train_end=stamps[2],
        test_start=stamps[2],
        test_end=stamps[-1] + pd.Timedelta(days=1),
        symbols=("AAA",),
    )
    history = training_history(dataset, fold, config)
    assert history["timestamp"].max() < fold.test_start
    assert bool(history["supervise"].all())

    scope = prediction_history(dataset, fold)
    assert scope["timestamp"].min() >= fold.train_start
    assert scope["timestamp"].max() < fold.test_end


def test_lookback_must_fit_the_patch_size(config):
    config["sequence"]["lookback"] = 5
    config["sequence"]["patch_length"] = 2
    with pytest.raises(ValueError, match="divisible"):
        sequence_settings(config)
