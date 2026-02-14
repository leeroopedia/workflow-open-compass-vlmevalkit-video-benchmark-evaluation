"""
Configuration loading and validation.

Reads YAML configuration files and merges them with command-line overrides
to produce a unified settings object for the evaluation pipeline.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


logger = logging.getLogger(__name__)


def load_config(config_path: str, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Load a YAML configuration file with optional overrides.

    Args:
        config_path: Path to the YAML config file.
        overrides: Dictionary of values to override in the loaded config.
            Supports dot-notation keys like "model.name".

    Returns:
        Merged configuration dictionary.

    Raises:
        FileNotFoundError: If config_path does not exist.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    if config is None:
        config = {}

    if overrides:
        config = _apply_overrides(config, overrides)

    logger.info("Loaded config from %s", config_path)
    return config


def _apply_overrides(config: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Apply dot-notation overrides to a nested config dict.

    Args:
        config: Base configuration dictionary.
        overrides: Flat dictionary with dot-notation keys (e.g., "model.name").

    Returns:
        Updated configuration dictionary.
    """
    for key, value in overrides.items():
        parts = key.split(".")
        target = config
        for part in parts[:-1]:
            if part not in target or not isinstance(target[part], dict):
                target[part] = {}
            target = target[part]
        target[parts[-1]] = value
    return config


def get_config_value(config: Dict[str, Any], key: str, default: Any = None) -> Any:
    """Retrieve a value from a nested config using dot-notation.

    Args:
        config: Configuration dictionary.
        key: Dot-notation key (e.g., "inference.api_nproc").
        default: Value to return if the key is not found.

    Returns:
        The configuration value, or default if not found.
    """
    parts = key.split(".")
    current = config
    for part in parts:
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current
