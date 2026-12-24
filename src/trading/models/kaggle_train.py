"""Train and score PatchTST and TFT with neuralforecast.

neuralforecast is imported only when a forecast is fit, so the local tests
do not need that package.
"""

import logging
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from trading.config import resolve_path
from trading.eval.splits import Split, training_row_mask
from trading.features.features import feature_columns
from trading.models.base import Model
from trading.models.kaggle_data import load_export
from trading.models.sequence import PREDICTION_COLUMNS, _device, _guard_lockbox
from trading.models.windows import sequence_settings

logger = logging.getLogger("trading.models.kaggle_train")

LIBRARY_MODELS = ("patchtst", "tft")
# Gradient steps for the published models. `sequence.epochs` is not reused as max_steps.
MAX_STEPS = 300

Forecaster = Callable[[pd.DataFrame, int, dict[str, Any]], pd.DataFrame]


def series_for_horizon(
    dataset: pd.DataFrame,
    fold: Split,
    config: dict[str, Any],
    horizon: str,
) -> tuple[pd.DataFrame, int]:
    """One regular series per symbol. The last `n_windows` rows are the test month.

    Training rows are the purged training window only. The embargo and the
    test month are not in that prefix, and a test row's own target is only in
    the holdout suffix.
    """
    settings = sequence_settings(config)
    features = feature_columns(config)
    target = f"target_{horizon}"
    scope = dataset.loc[
        dataset["symbol"].isin(fold.symbols)
        & (dataset["timestamp"] >= fold.train_start)
        & (dataset["timestamp"] < fold.test_end)
        & dataset["is_decision"].astype(bool)
    ].copy()
    scope = scope.dropna(subset=[target, *features])
    if scope.empty:
        return _empty_series(features), 0

    trainable = training_row_mask(scope["timestamp"], fold, config)
    train = scope.loc[trainable]
    test = scope.loc[(scope["timestamp"] >= fold.test_start) & (scope["timestamp"] < fold.test_end)]
    long_enough = set(train.groupby("symbol").size().loc[lambda counts: counts >= settings["lookback"]].index)
    test = test.loc[test["symbol"].isin(long_enough)]
    train = train.loc[train["symbol"].isin(long_enough)]
    if test.empty:
        return _empty_series(features), 0

    common: set[pd.Timestamp] | None = None
    for _, group in test.groupby("symbol", sort=False):
        stamps = set(group["timestamp"])
        common = stamps if common is None else common & stamps
    if not common:
        return _empty_series(features), 0
    test = test.loc[test["timestamp"].isin(common)]
    n_windows = int(test.groupby("symbol").size().min())

    pieces = []
    for symbol, train_group in train.groupby("symbol", sort=False):
        test_group = test.loc[test["symbol"] == symbol]
        if test_group.empty:
            continue
        ordered = pd.concat([train_group, test_group], ignore_index=True)
        ordered = ordered.sort_values("timestamp")
        piece = ordered.loc[:, features].copy()
        piece.insert(0, "y", ordered[target].to_numpy(dtype=float))
        piece.insert(0, "ds", pd.date_range("2000-01-01", periods=len(ordered), freq="h"))
        piece.insert(0, "unique_id", symbol)
        piece["real_timestamp"] = ordered["timestamp"].to_numpy()
        pieces.append(piece)
    if not pieces:
        return _empty_series(features), 0
    frame = pd.concat(pieces, ignore_index=True)
    _check_holdout(frame, n_windows, fold.test_start)
    return frame, n_windows


def collect_library_predictions(
    panel: pd.DataFrame,
    folds: list[Split],
    config: dict[str, Any],
    names: tuple[str, ...] = LIBRARY_MODELS,
    forecaster: Forecaster | None = None,
) -> dict[str, pd.DataFrame]:
    """Fit neuralforecast PatchTST and TFT on each fold and return their forecasts."""
    unknown = [name for name in names if name not in LIBRARY_MODELS]
    if unknown:
        raise ValueError(f"train_library_models only fits patchtst and tft, not {unknown}")
    chosen = tuple(names)
    predict = forecaster or (
        lambda frame, n_windows, fore_config: _neuralforecast_forecaster(
            frame, n_windows, fore_config, names=chosen
        )
    )
    written: dict[str, list[pd.DataFrame]] = {name: [] for name in chosen}
    for fold in folds:
        if not fold.symbols:
            continue
        for horizon in config["targets"]["horizons"]:
            frame, n_windows = series_for_horizon(panel, fold, config, horizon)
            if n_windows == 0:
                logger.info("fold %s %s: nothing to fit", fold.fold, horizon)
                continue
            forecasts = predict(frame, n_windows, config)
            mapped = forecasts.merge(
                frame[["unique_id", "ds", "real_timestamp"]],
                on=["unique_id", "ds"],
                how="inner",
            )
            for name in chosen:
                if name not in mapped.columns:
                    raise ValueError(f"Forecasts are missing the {name} column")
                part = pd.DataFrame({
                    "symbol": mapped["unique_id"].to_numpy(),
                    "timestamp": mapped["real_timestamp"].to_numpy(),
                    "prediction": mapped[name].to_numpy(dtype=float),
                    "horizon": horizon,
                    "fold": fold.fold,
                })
                part = part.dropna(subset=["prediction"])
                part = part.loc[
                    (part["timestamp"] >= fold.test_start) & (part["timestamp"] < fold.test_end)
                ]
                if not part.empty:
                    written[name].append(part)
    saved = {}
    for name, frames in written.items():
        if not frames:
            raise ValueError(f"{name} produced no predictions")
        predictions = pd.concat(frames, ignore_index=True)
        saved[name] = predictions.sort_values(["horizon", "fold", "timestamp", "symbol"]).reset_index(drop=True)
    return saved


def train_library_models(
    dataset_dir: str | Path,
    config: dict[str, Any],
    names: tuple[str, ...] = LIBRARY_MODELS,
    forecaster: Forecaster | None = None,
) -> dict[str, pd.DataFrame]:
    """Fit PatchTST and TFT per fold and write `{name}_predictions.parquet`.

    `forecaster` receives the neuralforecast frame, the holdout length, and the
    config, and returns `unique_id`, `ds`, and one column per model. The
    default builds `neuralforecast.models.PatchTST` and `TFT`.
    """
    unknown = [name for name in names if name not in LIBRARY_MODELS]
    if unknown:
        raise ValueError(f"train_library_models only fits patchtst and tft, not {unknown}")
    panel, folds, lockbox_start = load_export(dataset_dir)
    _guard_lockbox(panel, lockbox_start)
    saved = collect_library_predictions(panel, list(folds), config, names, forecaster)
    reports = resolve_path(config, "reports_dir")
    reports.mkdir(parents=True, exist_ok=True)
    for name, predictions in saved.items():
        predictions.to_parquet(reports / f"{name}_predictions.parquet", index=False)
    return saved


class LibraryModel(Model):
    """One neuralforecast model, one horizon. The weights are the published network."""

    def __init__(self, name: str, horizon: str, config: dict[str, Any]) -> None:
        if name not in LIBRARY_MODELS:
            known = ", ".join(LIBRARY_MODELS)
            raise ValueError(f"Unknown neuralforecast model {name!r}. Known models: {known}")
        horizons = list(config["targets"]["horizons"])
        if horizon not in horizons:
            raise ValueError(f"Unknown horizon {horizon!r}. Known horizons: {', '.join(horizons)}")
        self.name = name
        self.horizon = horizon
        self._config = config
        self._nf: Any = None

    def fit(self, train_data: pd.DataFrame) -> None:
        """Fit on decision rows. The test month is not included in `train_data`."""
        settings = sequence_settings(self._config)
        _device(settings["device"])
        frame = _series_from_rows(train_data, self._config, self.horizon, settings["lookback"])
        if frame.empty:
            raise ValueError(f"Not enough training rows for {self.name}")
        from neuralforecast import NeuralForecast

        device = "gpu" if settings["device"] == "cuda" else "cpu"
        model_frame = _fit_frame(frame, self.name)
        seen = model_frame.drop(columns=["real_timestamp"], errors="ignore")
        models = _library_models(settings, self._config, seen.columns, device, names=(self.name,))
        self._nf = NeuralForecast(models=models, freq="h")
        self._nf.fit(df=seen)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        """Forecast the next step and stamp it with each symbol's latest row."""
        if self._nf is None:
            raise ValueError("Load or fit the model before predicting")
        if features.empty:
            return pd.DataFrame(columns=PREDICTION_COLUMNS)
        frame = _series_from_rows(features, self._config, self.horizon, min_rows=1)
        if frame.empty:
            return pd.DataFrame(columns=PREDICTION_COLUMNS)
        model_frame = _fit_frame(frame, self.name)
        forecasts = self._nf.predict(df=model_frame.drop(columns=["real_timestamp"], errors="ignore"))
        if self.name not in forecasts.columns:
            raise ValueError(f"Forecasts are missing the {self.name} column")
        latest = model_frame.groupby("unique_id", sort=False)["real_timestamp"].max() if "real_timestamp" in model_frame.columns else frame.groupby("unique_id", sort=False)["real_timestamp"].max()
        out = pd.DataFrame({
            "symbol": forecasts["unique_id"].map(_series_symbol).to_numpy(),
            "prediction": forecasts[self.name].to_numpy(dtype=float),
        })
        out["timestamp"] = forecasts["unique_id"].map(latest)
        out = out.dropna(subset=["timestamp"])
        return out.loc[:, PREDICTION_COLUMNS].reset_index(drop=True)

    def save(self, path: str | Path) -> None:
        if self._nf is None:
            raise ValueError("Load or fit the model before saving")
        destination = Path(path)
        destination.mkdir(parents=True, exist_ok=True)
        self._nf.save(path=str(destination), overwrite=True, save_dataset=False)

    def load(self, path: str | Path) -> None:
        from neuralforecast import NeuralForecast

        self._nf = NeuralForecast.load(path=str(path))


def _neuralforecast_forecaster(
    frame: pd.DataFrame,
    n_windows: int,
    config: dict[str, Any],
    names: tuple[str, ...] = LIBRARY_MODELS,
) -> pd.DataFrame:
    import torch
    from neuralforecast import NeuralForecast

    settings = sequence_settings(config)
    device = "gpu" if torch.cuda.is_available() else "cpu"
    # PatchTST can only read the target series, so each clock is its own series.
    # TFT reads the features and is told to ignore the target history. The two
    # forecasts are mapped back onto the original symbol and synthetic timestamp.
    pieces = []
    if "patchtst" in names:
        pieces.append(_cross_validate_patchtst(settings, config, device, frame, n_windows, settings["lookback"]))
    other = tuple(name for name in names if name != "patchtst")
    for model in _library_models(settings, config, frame.columns, device, names=other):
        alias = str(model.alias)
        fitted = NeuralForecast(models=[model], freq="h")
        predicted = fitted.cross_validation(
            df=_model_frame(frame, alias),
            n_windows=n_windows,
            step_size=1,
            refit=False,
            val_size=0,
        )
        if alias not in predicted.columns:
            raise ValueError(f"Forecasts are missing the {alias} column")
        pieces.append(predicted.loc[:, ["unique_id", "ds", alias]])
    forecasts = pieces[0]
    for extra in pieces[1:]:
        forecasts = forecasts.merge(extra, on=["unique_id", "ds"], how="outer")
    return forecasts


def _model_frame(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """Columns this neuralforecast model is allowed to see."""
    if name == "patchtst":
        return frame.loc[:, ["unique_id", "ds", "y"]]
    drop = [column for column in ("real_timestamp",) if column in frame.columns]
    return frame.drop(columns=drop)


def _fit_frame(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """History for one fitted model. PatchTST is split so a day has one row per series."""
    if name == "patchtst":
        clocked = _clock_series(frame)
        if "real_timestamp" not in clocked.columns:
            return clocked.loc[:, ["unique_id", "ds", "y"]]
        return clocked.loc[:, ["unique_id", "ds", "y", "real_timestamp"]]
    return _model_frame(frame, name)


def _series_symbol(series_id: object) -> str:
    """Symbol stored in a neuralforecast id. A clock series is `SYMBOL|HH:MM`."""
    return str(series_id).rsplit("|", 1)[0]


def _clock_series(frame: pd.DataFrame) -> pd.DataFrame:
    """One series per symbol and clock.

    The 3-hour and until-close targets are still open at the next decision the
    same day. Putting those decisions in one series lets the model read a
    target that has not finished. A previous day at the same clock has finished.
    """
    if frame.empty:
        return frame.copy()
    if "real_timestamp" not in frame.columns:
        raise ValueError("PatchTST needs real_timestamp to separate clocks")
    work = frame.sort_values(["unique_id", "real_timestamp"]).copy()
    work["clock"] = pd.to_datetime(work["real_timestamp"]).dt.strftime("%H:%M")
    pieces = []
    for (symbol, clock), group in work.groupby(["unique_id", "clock"], sort=False):
        ordered = group.sort_values("real_timestamp")
        dates = pd.to_datetime(ordered["real_timestamp"]).dt.date
        if dates.duplicated().any():
            raise ValueError("PatchTST clock series has two rows on the same day")
        piece = ordered.copy()
        piece["unique_id"] = f"{symbol}|{clock}"
        piece["ds"] = pd.date_range("2000-01-01", periods=len(piece), freq="h")
        pieces.append(piece)
    if not pieces:
        return frame.iloc[0:0].copy()
    return pd.concat(pieces, ignore_index=True)


def _patchtst_groups(
    frame: pd.DataFrame,
    n_windows: int,
    lookback: int,
    patch_length: int,
) -> list[tuple[pd.DataFrame, int, int]]:
    """Clock series whose held-out suffix is the test month.

    Series that share a holdout length and a lookback are returned together.
    The lookback is the configured length when the past is long enough, and a
    shorter multiple of the patch length when a symbol has fewer finished days.
    """
    if n_windows < 1 or frame.empty:
        return []
    if patch_length < 1 or lookback < patch_length:
        raise ValueError("PatchTST lookback must cover one patch")
    work = frame.sort_values(["unique_id", "real_timestamp"])
    test_times: dict[str, set[pd.Timestamp]] = {}
    for symbol, group in work.groupby("unique_id", sort=False):
        if len(group) < n_windows:
            raise ValueError("a series is shorter than the test month")
        test_times[str(symbol)] = set(group.tail(n_windows)["real_timestamp"])
    clocked = _clock_series(work)
    grouped: dict[tuple[int, int], list[pd.DataFrame]] = {}
    for _, group in clocked.groupby("unique_id", sort=False):
        symbol = _series_symbol(group["unique_id"].iloc[0])
        ordered = group.sort_values("real_timestamp")
        is_test = ordered["real_timestamp"].isin(test_times[symbol])
        history = ordered.loc[~is_test]
        holdout = ordered.loc[is_test]
        if history.empty or holdout.empty:
            continue
        if (history["real_timestamp"] >= holdout["real_timestamp"].min()).any():
            raise ValueError("a clock series mixes the test month into its history")
        capable = min(lookback, len(history))
        capable -= capable % patch_length
        if capable < patch_length:
            continue
        piece = pd.concat([history, holdout], ignore_index=True)
        piece["ds"] = pd.date_range("2000-01-01", periods=len(piece), freq="h")
        grouped.setdefault((len(holdout), capable), []).append(piece)
    return [
        (pd.concat(pieces, ignore_index=True), length, size)
        for (length, size), pieces in grouped.items()
    ]


def _cross_validate_patchtst(
    settings: dict[str, Any],
    config: dict[str, Any],
    device: str,
    frame: pd.DataFrame,
    n_windows: int,
    lookback: int,
) -> pd.DataFrame:
    from neuralforecast import NeuralForecast

    forecasts = []
    groups = _patchtst_groups(frame, n_windows, lookback, int(settings["patch_length"]))
    for clock_frame, holdout, input_size in groups:
        sized = dict(settings)
        sized["lookback"] = input_size
        model = _library_models(sized, config, frame.columns, device, names=("patchtst",))[0]
        fitted = NeuralForecast(models=[model], freq="h")
        predicted = fitted.cross_validation(
            df=clock_frame.loc[:, ["unique_id", "ds", "y"]],
            n_windows=holdout,
            step_size=1,
            refit=False,
            val_size=0,
        )
        if "patchtst" not in predicted.columns:
            raise ValueError("Forecasts are missing the patchtst column")
        linked = predicted.merge(clock_frame[["unique_id", "ds", "real_timestamp"]], on=["unique_id", "ds"], how="inner")
        linked["symbol"] = linked["unique_id"].map(_series_symbol)
        origin = frame[["unique_id", "ds", "real_timestamp"]].rename(columns={"unique_id": "symbol", "ds": "origin_ds"})
        mapped = linked.merge(origin, on=["symbol", "real_timestamp"], how="inner")
        forecasts.append(pd.DataFrame({
            "unique_id": mapped["symbol"].to_numpy(),
            "ds": mapped["origin_ds"].to_numpy(),
            "patchtst": mapped["patchtst"].to_numpy(dtype=float),
        }))
    if not forecasts:
        raise ValueError("patchtst produced no clock series")
    return pd.concat(forecasts, ignore_index=True)


def _library_models(
    settings: dict[str, Any],
    config: dict[str, Any],
    columns: pd.Index,
    device: str,
    names: tuple[str, ...] = LIBRARY_MODELS,
) -> list[Any]:
    from neuralforecast.losses.pytorch import MSE
    from neuralforecast.models import TFT, PatchTST

    features = [column for column in settings["features"] if column in columns]
    seed = int(config["evaluation"]["seed"])
    shared = dict(
        h=1,
        input_size=settings["lookback"],
        hidden_size=settings["d_model"],
        learning_rate=settings["learning_rate"],
        max_steps=MAX_STEPS,
        batch_size=settings["batch_size"],
        scaler_type="standard",
        random_seed=seed,
        accelerator=device,
        # Kaggle's T4 session has two GPUs. Leaving devices unset makes
        # neuralforecast use every GPU and fork a worker after CUDA is already
        # initialized, which PyTorch rejects. One GPU stays in this process.
        devices=1,
        enable_progress_bar=False,
        logger=False,
    )
    models = []
    if "patchtst" in names:
        models.append(PatchTST(
            n_heads=settings["n_heads"],
            encoder_layers=settings["n_layers"],
            attn_dropout=settings["dropout"],
            patch_len=settings["patch_length"],
            stride=settings["patch_length"],
            revin=True,
            alias="patchtst",
            loss=MSE(),
            **shared,
        ))
    if "tft" in names:
        models.append(TFT(
            n_head=settings["n_heads"],
            dropout=settings["dropout"],
            attn_dropout=settings["dropout"],
            alias="tft",
            hist_exog_list=features,
            # The target history overlaps later decisions the same day. Zero it.
            # The features are known when the bar closes, and the label stays the future return.
            exclude_insample_y=True,
            loss=MSE(),
            **shared,
        ))
    return models


def _series_from_rows(
    frame: pd.DataFrame,
    config: dict[str, Any],
    horizon: str,
    min_rows: int,
) -> pd.DataFrame:
    """One regular hourly series per symbol, using realized targets only."""
    features = feature_columns(config)
    target = f"target_{horizon}"
    required = ["symbol", "timestamp", target, *features]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Rows are missing columns: {missing}")
    scope = frame
    if "is_decision" in scope.columns:
        scope = scope.loc[scope["is_decision"].astype(bool)]
    scope = scope.dropna(subset=[target, *features])
    if scope.empty:
        return _empty_series(features)
    long_enough = set(scope.groupby("symbol").size().loc[lambda counts: counts >= min_rows].index)
    scope = scope.loc[scope["symbol"].isin(long_enough)]
    pieces = []
    for symbol, group in scope.groupby("symbol", sort=False):
        ordered = group.sort_values("timestamp")
        piece = ordered.loc[:, features].copy()
        piece.insert(0, "y", ordered[target].to_numpy(dtype=float))
        piece.insert(0, "ds", pd.date_range("2000-01-01", periods=len(ordered), freq="h"))
        piece.insert(0, "unique_id", symbol)
        piece["real_timestamp"] = ordered["timestamp"].to_numpy()
        pieces.append(piece)
    if not pieces:
        return _empty_series(features)
    return pd.concat(pieces, ignore_index=True)


def _check_holdout(frame: pd.DataFrame, n_windows: int, test_start: pd.Timestamp) -> None:
    for _, group in frame.groupby("unique_id", sort=False):
        holdout = group.tail(n_windows)
        earlier = group.iloc[:-n_windows]
        if len(holdout) != n_windows:
            raise ValueError("a series is shorter than the test month")
        if (holdout["real_timestamp"] < test_start).any() or (earlier["real_timestamp"] >= test_start).any():
            raise ValueError("the neuralforecast holdout does not match the test month")


def _empty_series(features: list[str]) -> pd.DataFrame:
    columns = ["unique_id", "ds", "y", *features, "real_timestamp"]
    return pd.DataFrame(columns=columns)
