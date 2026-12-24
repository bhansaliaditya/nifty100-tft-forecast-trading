"""Upload the monthly panel to Kaggle, run the training notebook, download results.

The Kaggle token stays in the user's Kaggle config. This module never prints it.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from trading.config import PROJECT_ROOT
from trading.features.features import feature_columns

logger = logging.getLogger("trading.pipelines.kaggle_sync")

CODE_DATASET = "adi271/nifty100-code"
LIVE_DATASET = "adi271/nifty100-live"
KERNEL = "adi271/nifty100-weekly-retrain"


def export_live_panel(
    dataset: pd.DataFrame,
    config: dict[str, Any],
    dest: str | Path,
    job: dict[str, Any],
) -> Path:
    """Write the full panel, including months after the original lockbox."""
    targets = [f"target_{horizon}" for horizon in config["targets"]["horizons"]]
    columns = ["symbol", "timestamp", "is_decision", "eligible", *feature_columns(config), *targets]
    missing = [column for column in columns if column not in dataset.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    destination = Path(dest)
    destination.mkdir(parents=True, exist_ok=True)
    dataset.loc[:, columns].to_parquet(destination / "panel.parquet", index=False)
    (destination / "job.json").write_text(json.dumps(job, indent=2, default=str))
    return destination


def package_code(config: dict[str, Any], dest: str | Path) -> Path:
    """Zip `src/trading` and copy `config.yaml` for the Kaggle code dataset."""
    destination = Path(dest)
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "src.zip"
    source = PROJECT_ROOT / "src" / "trading"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        for path in source.rglob("*"):
            if path.is_file() and path.suffix != ".pyc":
                zipped.write(path, Path("trading") / path.relative_to(source))
    shutil.copy2(PROJECT_ROOT / "config.yaml", destination / "config.yaml")
    _write_dataset_metadata(destination, CODE_DATASET, "Nifty 100 training code")
    return destination


def upload_dataset(folder: str | Path, message: str) -> None:
    folder = Path(folder)
    metadata = folder / "dataset-metadata.json"
    if not metadata.is_file():
        raise FileNotFoundError(f"Missing {metadata}")
    dataset_id = json.loads(metadata.read_text())["id"]
    created = _kaggle(["datasets", "status", dataset_id], check=False)
    if created.returncode != 0:
        _kaggle(["datasets", "create", "-p", str(folder), "-r", "zip"])
    else:
        _kaggle(["datasets", "version", "-p", str(folder), "-m", message, "-r", "zip"])
    _wait_for_dataset(dataset_id)


def _wait_for_dataset(dataset_id: str, timeout_seconds: int = 600, poll_seconds: int = 10) -> None:
    deadline = time.time() + timeout_seconds
    last = ""
    while time.time() < deadline:
        result = _kaggle(["datasets", "status", dataset_id], check=False)
        last = ((result.stdout or "") + (result.stderr or "")).strip()
        if result.returncode == 0 and "ready" in last.lower():
            logger.info("dataset %s is ready", dataset_id)
            return
        time.sleep(poll_seconds)
    raise TimeoutError(f"Kaggle dataset {dataset_id} was not ready: {last}")


def push_kernel(folder: str | Path) -> None:
    _kaggle(["kernels", "push", "-p", str(folder)])


def kernel_status(kernel: str = KERNEL) -> str:
    result = _kaggle(["kernels", "status", kernel])
    text = (result.stdout or "") + (result.stderr or "")
    for status in ("COMPLETE", "ERROR", "CANCELLED", "RUNNING", "QUEUED"):
        if status in text.upper() or status.lower() in text.lower():
            return status
    return text.strip() or "UNKNOWN"


def wait_for_kernel(kernel: str = KERNEL, timeout_seconds: int = 6 * 60 * 60, poll_seconds: int = 30) -> str:
    deadline = time.time() + timeout_seconds
    last = ""
    while time.time() < deadline:
        last = kernel_status(kernel)
        logger.info("kernel %s status %s", kernel, last)
        if last in {"COMPLETE", "ERROR", "CANCELLED"}:
            return last
        time.sleep(poll_seconds)
    raise TimeoutError(f"Kaggle kernel {kernel} still {last} after {timeout_seconds}s")


def download_kernel_output(dest: str | Path, kernel: str = KERNEL) -> Path:
    destination = Path(dest)
    destination.mkdir(parents=True, exist_ok=True)
    _kaggle(["kernels", "output", kernel, "-p", str(destination)])
    return destination


def prepare_kernel_folder(config: dict[str, Any], dest: str | Path) -> Path:
    destination = Path(dest)
    destination.mkdir(parents=True, exist_ok=True)
    notebook = PROJECT_ROOT / "kaggle" / "weekly_retrain.ipynb"
    shutil.copy2(notebook, destination / "weekly_retrain.ipynb")
    metadata = {
        "id": KERNEL,
        "title": "Nifty100 Weekly Retrain",
        "code_file": "weekly_retrain.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "true",
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [LIVE_DATASET, CODE_DATASET],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (destination / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
    return destination


def _write_dataset_metadata(folder: Path, dataset_id: str, title: str) -> None:
    payload = {
        "title": title,
        "id": dataset_id,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (folder / "dataset-metadata.json").write_text(json.dumps(payload, indent=2))


def write_live_dataset_metadata(folder: str | Path) -> None:
    _write_dataset_metadata(Path(folder), LIVE_DATASET, "Nifty 100 live panel")


def _kaggle(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    command = ["kaggle", *args]
    logger.info("running %s", " ".join(command))
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if check and result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"kaggle {' '.join(args)} failed: {detail}")
    return result
