"""Lookback windows and a scaler fitted on training rows only.

A window ending at a bar uses that bar and the bars before it. A later bar never
enters it. The scaler is fitted by the caller on the training window and then
applied to whatever frame is scored, so test-month values cannot move the mean
or the scale.
"""

from typing import Any

import numpy as np
import pandas as pd

from trading.eval.splits import Split, training_row_mask
from trading.features.features import feature_columns


class TrainScaler:
    """Mean and scale of the training rows. A constant column is left unscaled."""

    def fit(self, frame: pd.DataFrame, columns: list[str]) -> None:
        if frame.empty:
            raise ValueError("No rows to fit the scaler")
        values = frame.loc[:, columns].astype("float64")
        self.columns = list(columns)
        self.mean_ = values.mean()
        self.std_ = values.std(ddof=0)
        if self.mean_.isna().any() or self.std_.isna().any():
            missing = [column for column in columns if pd.isna(self.mean_[column]) or pd.isna(self.std_[column])]
            raise ValueError(f"Training rows have no values for: {missing}")
        self.std_ = self.std_.mask(self.std_ < 1e-8, 1.0)

    def transform(self, frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        if not hasattr(self, "mean_"):
            raise ValueError("Fit the scaler before transforming")
        out = frame.copy()
        out[columns] = (out.loc[:, columns].astype("float64") - self.mean_) / self.std_
        return out

    def state(self) -> dict[str, Any]:
        return {
            "columns": self.columns,
            "mean": [float(self.mean_[column]) for column in self.columns],
            "std": [float(self.std_[column]) for column in self.columns],
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "TrainScaler":
        scaler = cls()
        scaler.columns = list(state["columns"])
        scaler.mean_ = pd.Series(state["mean"], index=scaler.columns, dtype="float64")
        scaler.std_ = pd.Series(state["std"], index=scaler.columns, dtype="float64")
        return scaler


def make_windows(
    frame: pd.DataFrame,
    columns: list[str],
    lookback: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    """One window per row that has `lookback` complete bars of its own past.

    The window's last row is the row being scored. Rows with a missing feature
    anywhere in that past are left out. The index frame keeps the original
    timezone of `timestamp`.
    """
    if lookback < 2:
        raise ValueError("lookback must be at least 2")
    missing = [column for column in ("symbol", "timestamp", *columns) if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if frame.empty:
        return np.empty((0, lookback, len(columns))), pd.DataFrame(columns=["symbol", "timestamp"])

    ordered = frame.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    if ordered.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("windows need one row per symbol and timestamp")

    values = ordered.loc[:, columns].to_numpy(dtype=float)
    symbols = ordered["symbol"].to_numpy()
    positions: list[int] = []
    windows: list[np.ndarray] = []
    start = 0
    count = len(ordered)
    while start < count:
        symbol = symbols[start]
        end = start + 1
        while end < count and symbols[end] == symbol:
            end += 1
        block = values[start:end]
        for offset in range(lookback - 1, end - start):
            window = block[offset - lookback + 1:offset + 1]
            if np.isnan(window).any():
                continue
            windows.append(window)
            positions.append(start + offset)
        start = end

    index = ordered.iloc[positions][["symbol", "timestamp"]].reset_index(drop=True)
    if not windows:
        return np.empty((0, lookback, len(columns))), index
    return np.stack(windows).astype(np.float32), index


def training_history(dataset: pd.DataFrame, fold: Split, config: dict[str, Any]) -> pd.DataFrame:
    """Training-window bars for the fold, with a `supervise` flag on rows the loss may use.

    History bars stay in the frame so a window can see them. Only a decision row
    inside the purged training mask, with a real target, is supervised. Test-month
    bars are not in this frame.
    """
    horizons = list(config["targets"]["horizons"])
    targets = [f"target_{horizon}" for horizon in horizons]
    stamps = dataset["timestamp"]
    chosen = dataset["symbol"].isin(fold.symbols) & (stamps >= fold.train_start) & (stamps < fold.train_end)
    history = dataset.loc[chosen].copy()
    if history.empty:
        history["supervise"] = False
        return history
    supervised = (
        training_row_mask(history["timestamp"], fold, config)
        & history["is_decision"].astype(bool)
        & history["eligible"].astype(bool)
        & history[targets].notna().any(axis=1)
    )
    history["supervise"] = supervised.to_numpy()
    return history


def prediction_history(dataset: pd.DataFrame, fold: Split) -> pd.DataFrame:
    """Bars a test-month window may look back on: the training window through the test month.

    Rows at or after the test month's end are excluded, so the lockbox and the
    next fold are not visible. A window still ends on its own bar.
    """
    stamps = dataset["timestamp"]
    chosen = dataset["symbol"].isin(fold.symbols) & (stamps >= fold.train_start) & (stamps < fold.test_end)
    return dataset.loc[chosen].copy()


def sequence_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Checked sequence hyperparameters. Raises when the patch grid does not fit."""
    raw = config["sequence"]
    lookback = int(raw["lookback"])
    patch_length = int(raw["patch_length"])
    d_model = int(raw["d_model"])
    n_heads = int(raw["n_heads"])
    n_layers = int(raw["n_layers"])
    epochs = int(raw["epochs"])
    batch_size = int(raw["batch_size"])
    learning_rate = float(raw["learning_rate"])
    dropout = float(raw["dropout"])
    device = str(raw["device"])
    if lookback < 2:
        raise ValueError("sequence.lookback must be at least 2")
    if patch_length < 1 or lookback % patch_length != 0:
        raise ValueError("sequence.lookback must be divisible by sequence.patch_length")
    if n_heads < 1 or d_model % n_heads != 0:
        raise ValueError("sequence.d_model must be divisible by sequence.n_heads")
    if n_layers < 1 or epochs < 1 or batch_size < 1:
        raise ValueError("sequence training sizes must be at least 1")
    if learning_rate <= 0:
        raise ValueError("sequence.learning_rate must be positive")
    if device not in {"cpu", "cuda"}:
        raise ValueError("sequence.device must be cpu or cuda")
    if not 0 <= dropout < 1:
        raise ValueError("sequence.dropout must be in [0, 1)")
    return {
        "lookback": lookback,
        "patch_length": patch_length,
        "d_model": d_model,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "dropout": dropout,
        "device": device,
        "features": feature_columns(config),
        "horizons": list(config["targets"]["horizons"]),
    }
