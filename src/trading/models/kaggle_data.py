"""Export the walk-forward panel for the Kaggle notebook, and load it back.

The lockbox is not written. Sequence models train on this file; they do not
rebuild the split from a later copy of the bars, so the notebook cannot score
the months that phase 8 keeps untouched.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from trading.eval.splits import Split, walk_forward_splits
from trading.features.features import feature_columns


def export_kaggle_dataset(
    bars: pd.DataFrame,
    dataset: pd.DataFrame,
    config: dict[str, Any],
    dest: str | Path,
) -> Path:
    """Write `panel.parquet` and `folds.json`. Rows at the lockbox are omitted."""
    folds = walk_forward_splits(bars, config)
    targets = [f"target_{horizon}" for horizon in config["targets"]["horizons"]]
    columns = ["symbol", "timestamp", "is_decision", "eligible", *feature_columns(config), *targets]
    missing = [column for column in columns if column not in dataset.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")

    panel = dataset.loc[dataset["timestamp"] < folds.lockbox_start, columns].copy()
    destination = Path(dest)
    destination.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(destination / "panel.parquet", index=False)
    payload = {
        "lockbox_start": pd.Timestamp(folds.lockbox_start).isoformat(),
        "folds": [
            {
                "fold": fold.fold,
                "train_start": pd.Timestamp(fold.train_start).isoformat(),
                "train_end": pd.Timestamp(fold.train_end).isoformat(),
                "test_start": pd.Timestamp(fold.test_start).isoformat(),
                "test_end": pd.Timestamp(fold.test_end).isoformat(),
                "symbols": list(fold.symbols),
            }
            for fold in folds.folds
        ],
    }
    (destination / "folds.json").write_text(json.dumps(payload))
    return destination


def load_export(dataset_dir: str | Path) -> tuple[pd.DataFrame, list[Split], pd.Timestamp]:
    """Read an export. Raises when the panel or a fold reaches the lockbox."""
    directory = Path(dataset_dir)
    panel = pd.read_parquet(directory / "panel.parquet")
    payload = json.loads((directory / "folds.json").read_text())
    lockbox_start = pd.Timestamp(payload["lockbox_start"])
    if not panel.empty and pd.Timestamp(panel["timestamp"].max()) >= lockbox_start:
        raise ValueError("exported panel reaches the lockbox")

    folds = []
    for row in payload["folds"]:
        fold = Split(
            fold=int(row["fold"]),
            train_start=pd.Timestamp(row["train_start"]),
            train_end=pd.Timestamp(row["train_end"]),
            test_start=pd.Timestamp(row["test_start"]),
            test_end=pd.Timestamp(row["test_end"]),
            symbols=tuple(row["symbols"]),
        )
        if fold.test_start < fold.train_end or fold.test_end > lockbox_start:
            raise ValueError(f"fold {fold.fold} overlaps its training window or the lockbox")
        folds.append(fold)
    return panel, folds, lockbox_start


def _main() -> None:
    from trading.config import load_config, resolve_path
    from trading.logging_setup import setup_logging
    from trading.models.baseline import _load_bars, assemble_dataset

    config = load_config()
    setup_logging(config["logging"]["level"], resolve_path(config, "logs_dir") / "kaggle_export.log")
    bars = _load_bars(config)
    dataset = assemble_dataset(bars, config)
    destination = export_kaggle_dataset(bars, dataset, config, resolve_path(config, "data_dir") / "kaggle")
    print(f"wrote {destination}")


if __name__ == "__main__":
    _main()
