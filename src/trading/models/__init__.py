import os

# LightGBM and PyTorch each ship their own OpenMP. On macOS the second native
# library aborts unless this is set before either one is imported.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from trading.models.base import Model
from trading.models.baseline import BaselineReport, assemble_dataset, fold_frames, run_baseline
from trading.models.kaggle_data import export_kaggle_dataset, load_export
from trading.models.lgbm import LightGBMModel
from trading.models.registry import build_model
from trading.models.sequence import run_sequence, score_predictions

__all__ = [
    "BaselineReport",
    "LightGBMModel",
    "Model",
    "assemble_dataset",
    "build_model",
    "export_kaggle_dataset",
    "fold_frames",
    "load_export",
    "run_baseline",
    "run_sequence",
    "score_predictions",
]
