"""Load the current champion and forecast a live decision hour.

Walk-forward `predict` still needs a realized target. Live rows do not have
one yet, so this module builds a history that keeps the current closed bar
and asks the fitted model for the next step.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from trading.config import resolve_path
from trading.features.features import feature_columns
from trading.models.kaggle_train import (
    LIBRARY_MODELS,
    LibraryModel,
    _empty_series,
    _fit_frame,
    _series_symbol,
)
from trading.models.lgbm import LightGBMModel
from trading.models.sequence import PREDICTION_COLUMNS
from trading.models.windows import sequence_settings

logger = logging.getLogger("trading.models.champion")

POINTER_FILE = "champion_v1.json"


class Predictor(Protocol):
    def predict_hour(self, dataset: pd.DataFrame, stamp: pd.Timestamp, horizon: str) -> pd.DataFrame:
        ...


def load_pointer(config: dict[str, Any]) -> dict[str, Any]:
    path = resolve_path(config, "models_dir") / POINTER_FILE
    if not path.is_file():
        reports = resolve_path(config, "reports_dir") / "champion_v1.json"
        if reports.is_file():
            payload = json.loads(reports.read_text())
            return {"model": payload["model"], "version": payload.get("name", "champion_v1")}
        raise FileNotFoundError(f"Champion pointer is missing: {path}")
    return json.loads(path.read_text())


def active_model_name(config: dict[str, Any]) -> str | None:
    """Champion model name, or None when no pointer is on disk."""
    try:
        return str(load_pointer(config)["model"])
    except (FileNotFoundError, KeyError, TypeError, json.JSONDecodeError, OSError):
        return None


def champion_dir(config: dict[str, Any], version: str | None = None) -> Path:
    pointer = load_pointer(config)
    name = version or pointer["version"]
    return resolve_path(config, "models_dir") / name / pointer["model"]


def live_model_path(config: dict[str, Any], horizon: str, version: str | None = None) -> Path:
    pointer = load_pointer(config)
    folder = champion_dir(config, version)
    if pointer["model"] == "lightgbm":
        return folder / f"{horizon}.txt"
    return folder / horizon


def production_train_rows(
    dataset: pd.DataFrame,
    config: dict[str, Any],
    horizon: str,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    """Decision rows with a finished target, inside the last training window before `as_of`."""
    target = f"target_{horizon}"
    features = feature_columns(config)
    stamp = pd.Timestamp(as_of)
    months = int(config["evaluation"]["train_months"])
    start = stamp - pd.DateOffset(months=months)
    stamps = pd.to_datetime(dataset["timestamp"])
    keep = (
        dataset["is_decision"].astype(bool)
        & dataset["eligible"].astype(bool)
        & dataset[target].notna()
        & (stamps >= start)
        & (stamps < stamp.normalize())
    )
    rows = dataset.loc[keep, ["symbol", "timestamp", "is_decision", "eligible", target, *features]].copy()
    if rows.empty:
        raise ValueError(f"No production training rows for {horizon} before {stamp.date()}")
    return rows


def fit_production_champion(
    dataset: pd.DataFrame,
    config: dict[str, Any],
    as_of: pd.Timestamp,
    name: str | None = None,
) -> Path:
    """Fit the champion on the latest finished window and save the weights."""
    pointer = load_pointer(config)
    model_name = name or pointer["model"]
    destination = resolve_path(config, "models_dir") / pointer["version"] / model_name
    destination.mkdir(parents=True, exist_ok=True)
    for horizon in config["targets"]["horizons"]:
        train = production_train_rows(dataset, config, horizon, as_of)
        logger.info("fitting production %s %s on %d rows", model_name, horizon, len(train))
        if model_name == "lightgbm":
            model = LightGBMModel(horizon, config)
            model.fit(train)
            model.save(destination / f"{horizon}.txt")
        elif model_name in LIBRARY_MODELS:
            model = LibraryModel(model_name, horizon, config)
            model.fit(train)
            model.save(destination / horizon)
        else:
            raise ValueError(f"Unknown champion model {model_name!r}")
    meta = {
        "model": model_name,
        "version": pointer["version"],
        "trained_through": pd.Timestamp(as_of).normalize().isoformat(),
        "horizons": list(config["targets"]["horizons"]),
    }
    (destination / "meta.json").write_text(json.dumps(meta, indent=2))
    return destination


class ChampionPredictor:
    """Forecast the traded horizon with the saved champion weights."""

    def __init__(self, config: dict[str, Any]) -> None:
        self._config = config
        self._pointer = load_pointer(config)
        self._models: dict[str, Any] = {}

    def load(self) -> None:
        name = self._pointer["model"]
        for horizon in self._config["targets"]["horizons"]:
            path = live_model_path(self._config, horizon)
            if name == "lightgbm":
                if not path.is_file():
                    raise FileNotFoundError(f"Champion weights are missing: {path}")
                model = LightGBMModel(horizon, self._config)
                model.load(path)
            elif name in LIBRARY_MODELS:
                if not path.is_dir():
                    raise FileNotFoundError(f"Champion weights are missing: {path}")
                model = LibraryModel(name, horizon, self._config)
                model.load(path)
                _cpu_if_needed(model)
            else:
                raise ValueError(f"Unknown champion model {name!r}")
            self._models[horizon] = model

    def predict_hour(self, dataset: pd.DataFrame, stamp: pd.Timestamp, horizon: str) -> pd.DataFrame:
        if horizon not in self._models:
            self.load()
        model = self._models[horizon]
        current = _current_rows(dataset, stamp)
        if current.empty:
            return pd.DataFrame(columns=PREDICTION_COLUMNS)
        if self._pointer["model"] == "lightgbm":
            return model.predict(current)
        history = live_series(dataset, self._config, horizon, stamp)
        return forecast_live(model, history)


def live_series(
    dataset: pd.DataFrame,
    config: dict[str, Any],
    horizon: str,
    stamp: pd.Timestamp,
) -> pd.DataFrame:
    """History for a live forecast. The current bar keeps its features and a blank target."""
    settings = sequence_settings(config)
    features = feature_columns(config)
    target = f"target_{horizon}"
    required = ["symbol", "timestamp", target, *features]
    missing = [column for column in required if column not in dataset.columns]
    if missing:
        raise ValueError(f"Rows are missing columns: {missing}")
    scope = dataset
    if "is_decision" in scope.columns:
        scope = scope.loc[scope["is_decision"].astype(bool)]
    if "eligible" in scope.columns:
        scope = scope.loc[scope["eligible"].astype(bool)]
    scope = scope.dropna(subset=features)
    current = pd.Timestamp(stamp)
    pieces = []
    for symbol, group in scope.groupby("symbol", sort=False):
        ordered = group.sort_values("timestamp")
        past = ordered.loc[ordered["timestamp"] < current].dropna(subset=[target])
        now = ordered.loc[ordered["timestamp"] == current]
        if now.empty or len(past) < settings["lookback"]:
            continue
        hist = pd.concat([past, now], ignore_index=True)
        labels = hist[target].to_numpy(dtype=float)
        labels = np.where(np.isnan(labels), 0.0, labels)
        piece = hist.loc[:, features].copy()
        piece.insert(0, "y", labels)
        piece.insert(0, "ds", pd.date_range("2000-01-01", periods=len(hist), freq="h"))
        piece.insert(0, "unique_id", symbol)
        piece["real_timestamp"] = hist["timestamp"].to_numpy()
        pieces.append(piece)
    if not pieces:
        return _empty_series(features)
    return pd.concat(pieces, ignore_index=True)


def forecast_live(model: LibraryModel, history: pd.DataFrame) -> pd.DataFrame:
    """Ask a fitted neuralforecast model for the step after the current bar."""
    if history.empty:
        return pd.DataFrame(columns=PREDICTION_COLUMNS)
    if model._nf is None:
        raise ValueError("Load or fit the model before predicting")
    model_frame = _fit_frame(history, model.name)
    forecasts = model._nf.predict(df=model_frame.drop(columns=["real_timestamp"], errors="ignore"))
    if model.name not in forecasts.columns:
        raise ValueError(f"Forecasts are missing the {model.name} column")
    latest = (
        model_frame.groupby("unique_id", sort=False)["real_timestamp"].max()
        if "real_timestamp" in model_frame.columns
        else history.groupby("unique_id", sort=False)["real_timestamp"].max()
    )
    out = pd.DataFrame({
        "symbol": forecasts["unique_id"].map(_series_symbol).to_numpy(),
        "prediction": forecasts[model.name].to_numpy(dtype=float),
    })
    out["timestamp"] = forecasts["unique_id"].map(latest)
    out = out.dropna(subset=["timestamp", "prediction"])
    return out.loc[:, PREDICTION_COLUMNS].reset_index(drop=True)


def _cpu_if_needed(model: LibraryModel) -> None:
    """Kaggle saves GPU trainer settings. Local inference falls back to CPU."""
    import torch

    if torch.cuda.is_available() or model._nf is None:
        return
    for item in model._nf.models:
        kwargs = getattr(item, "trainer_kwargs", None)
        if isinstance(kwargs, dict):
            kwargs["accelerator"] = "cpu"
            kwargs["devices"] = 1


def _current_rows(dataset: pd.DataFrame, stamp: pd.Timestamp) -> pd.DataFrame:
    stamps = pd.to_datetime(dataset["timestamp"])
    rows = dataset.loc[stamps == pd.Timestamp(stamp)].copy()
    if "is_decision" in rows.columns:
        rows = rows.loc[rows["is_decision"].astype(bool)]
    if "eligible" in rows.columns:
        rows = rows.loc[rows["eligible"].astype(bool)]
    return rows.reset_index(drop=True)
