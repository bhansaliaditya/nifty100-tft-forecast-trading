import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

REQUIRED_SECTIONS = (
    "project",
    "market",
    "universe",
    "data",
    "targets",
    "portfolio",
    "costs",
    "evaluation",
    "models",
    "retrain",
    "paths",
    "logging",
    "alerts",
)


class ConfigError(ValueError):
    pass


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load config.yaml (or the file in $TRADING_CONFIG) and secrets from .env."""
    load_dotenv(PROJECT_ROOT / ".env")

    config_path = Path(path or os.environ.get("TRADING_CONFIG") or DEFAULT_CONFIG_PATH)
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")

    with config_path.open() as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ConfigError(f"Config file is empty or not a mapping: {config_path}")

    missing = [s for s in REQUIRED_SECTIONS if s not in config]
    if missing:
        raise ConfigError(f"Config is missing sections: {', '.join(missing)}")

    return config


def resolve_path(config: dict[str, Any], key: str) -> Path:
    """Return an absolute path for an entry in the `paths` section."""
    try:
        value = config["paths"][key]
    except KeyError as exc:
        raise ConfigError(f"Unknown path key: {key}") from exc
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path
