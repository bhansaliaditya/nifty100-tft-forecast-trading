"""The interface every model implements.

The backtester only sees `predict`, so a LightGBM model and a later deep model
return the same frame: one row per stock and time, with a `prediction` column.
"""

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd


class Model(ABC):
    """`fit` sees training rows only. `predict` scores a later window. `save` and `load` round-trip the weights."""

    name: str

    @abstractmethod
    def fit(self, train_data: pd.DataFrame) -> None:
        """Train on rows that contain the feature columns and this model's target."""

    @abstractmethod
    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        """Score each row. The result has `symbol`, `timestamp`, and `prediction`."""

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Write the fitted model to `path`."""

    @abstractmethod
    def load(self, path: str | Path) -> None:
        """Replace the current weights with the model stored at `path`."""
