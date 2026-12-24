"""One LightGBM regression per horizon.

Trees use the raw feature values. Nothing is scaled here: a tree splits on a
threshold, so the units of each column do not change the fit. Rows with an
empty target are dropped. Empty feature values are left for LightGBM to route
down their own branch. The target column is never a feature.
"""

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from trading.features.features import feature_columns
from trading.models.base import Model

PREDICTION_COLUMNS = ["symbol", "timestamp", "prediction"]


class LightGBMModel(Model):
    name = "lightgbm"

    def __init__(self, horizon: str, config: dict[str, Any]) -> None:
        horizons = config["targets"]["horizons"]
        if horizon not in horizons:
            known = ", ".join(horizons)
            raise ValueError(f"Unknown horizon {horizon!r}. Known horizons: {known}")
        self.horizon = horizon
        self._config = config
        self._features = feature_columns(config)
        self._target = f"target_{horizon}"
        self._booster: lgb.Booster | None = None

    @property
    def feature_names(self) -> list[str]:
        return list(self._features)

    def fit(self, train_data: pd.DataFrame) -> None:
        missing = [column for column in (*self._features, self._target) if column not in train_data.columns]
        if missing:
            raise ValueError(f"Training rows are missing columns: {missing}")
        rows = train_data.dropna(subset=[self._target])
        if len(rows) < 2:
            raise ValueError(f"Not enough training rows for {self.horizon}: {len(rows)}")

        features = rows.loc[:, self._features].astype("float64")
        labels = rows[self._target].astype("float64")
        dataset = lgb.Dataset(features, label=labels.to_numpy(), feature_name=self._features, free_raw_data=True)
        settings = self._config["lightgbm"]
        seed = int(self._config["evaluation"]["seed"])
        self._booster = lgb.train(
            {
                "objective": "regression",
                "metric": "l2",
                "learning_rate": float(settings["learning_rate"]),
                "num_leaves": int(settings["num_leaves"]),
                "min_data_in_leaf": int(settings["min_child_samples"]),
                "feature_fraction": float(settings["colsample_bytree"]),
                "bagging_fraction": float(settings["subsample"]),
                "bagging_freq": 1,
                "lambda_l2": float(settings["reg_lambda"]),
                "seed": seed,
                "feature_fraction_seed": seed,
                "bagging_seed": seed,
                "data_random_seed": seed,
                "verbosity": -1,
            },
            dataset,
            num_boost_round=int(settings["n_estimators"]),
        )

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        if self._booster is None:
            raise ValueError("Load or fit the model before predicting")
        missing = [column for column in ("symbol", "timestamp", *self._features) if column not in features.columns]
        if missing:
            raise ValueError(f"Feature rows are missing columns: {missing}")
        if features.empty:
            return pd.DataFrame(columns=PREDICTION_COLUMNS)

        scored = self._booster.predict(features.loc[:, self._features].astype("float64"))
        return pd.DataFrame({
            "symbol": features["symbol"].to_numpy(),
            "timestamp": features["timestamp"].to_numpy(),
            "prediction": np.asarray(scored, dtype=float),
        })

    def save(self, path: str | Path) -> None:
        if self._booster is None:
            raise ValueError("Load or fit the model before saving")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self._booster.save_model(str(destination))
        meta = {
            "name": self.name,
            "horizon": self.horizon,
            "features": self._features,
            "target": self._target,
        }
        destination.with_suffix(destination.suffix + ".meta.json").write_text(json.dumps(meta))

    def load(self, path: str | Path) -> None:
        source = Path(path)
        meta_path = source.with_suffix(source.suffix + ".meta.json")
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            if meta["horizon"] != self.horizon:
                raise ValueError(
                    f"Saved model is for {meta['horizon']}, this model is for {self.horizon}"
                )
            self._features = list(meta["features"])
        self._booster = lgb.Booster(model_file=str(source))
