"""Build any of the three models by the name stored in `config.yaml`."""

from typing import Any

from trading.models.base import Model
from trading.models.kaggle_train import LIBRARY_MODELS, LibraryModel
from trading.models.lgbm import LightGBMModel


def build_model(name: str, horizon: str, config: dict[str, Any]) -> Model:
    """A fitted model is still one `predict` frame: symbol, timestamp, prediction."""
    if name == "lightgbm":
        return LightGBMModel(horizon, config)
    if name in LIBRARY_MODELS:
        return LibraryModel(name, horizon, config)
    known = ", ".join(["lightgbm", *LIBRARY_MODELS])
    raise ValueError(f"Unknown model {name!r}. Known models: {known}")
