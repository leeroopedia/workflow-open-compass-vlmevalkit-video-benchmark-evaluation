"""
Environment setup and logging configuration.

Handles loading API keys from .env files, configuring the LMUData root
directory for video dataset storage, and setting up structured logging.
"""

import logging
import os
from pathlib import Path
from typing import Optional


logger = logging.getLogger(__name__)


def load_env(env_file: Optional[str] = None) -> None:
    """Load environment variables from a .env file.

    Searches for a .env file in the project root or at the specified path.
    Sets API keys (OPENAI_API_KEY, etc.) and data paths into os.environ.

    Args:
        env_file: Path to .env file. If None, searches the current directory
            and parent directories.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:
        logger.warning(
            "python-dotenv not installed. Install with: pip install python-dotenv"
        )
        return

    if env_file is not None:
        env_path = Path(env_file)
    else:
        env_path = Path.cwd() / ".env"
        if not env_path.exists():
            env_path = Path.cwd().parent / ".env"

    if env_path.exists():
        load_dotenv(str(env_path), override=False)
        logger.info("Loaded environment from %s", env_path)
    else:
        logger.info(
            "No .env file found. Set API keys via environment variables directly."
        )

    _configure_data_root()


def _configure_data_root() -> None:
    """Set default LMUData path if not already configured."""
    if "LMUData" not in os.environ:
        default_root = Path.home() / "LMUData"
        os.environ["LMUData"] = str(default_root)
        logger.info("LMUData root set to default: %s", default_root)
    else:
        logger.info("LMUData root: %s", os.environ["LMUData"])


def setup_logging(level: int = logging.INFO) -> None:
    """Configure structured logging for the evaluation pipeline.

    Args:
        level: Logging level (default: logging.INFO).
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
