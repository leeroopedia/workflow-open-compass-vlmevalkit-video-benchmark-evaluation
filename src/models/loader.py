"""
Model loading utilities.

Loads a VLM from VLMEvalKit's supported_VLM registry by name,
instantiating it with configured parameters.
"""

import logging
from typing import Any, Optional


logger = logging.getLogger(__name__)


def load_model(model_name: str, model_path: Optional[str] = None) -> Any:
    """Instantiate a video-capable model from VLMEvalKit's registry.

    Looks up the model in VLMEvalKit's ``supported_VLM`` dictionary and
    calls the registered ``functools.partial`` constructor.

    Args:
        model_name: Name of the model in the supported_VLM registry
            (e.g., "Video-LLaVA-7B", "InternVL2-8B").
        model_path: Optional override for the model weights path.
            If None, uses the default path from the registry.

    Returns:
        Instantiated model object.

    Raises:
        ImportError: If VLMEvalKit is not installed.
        KeyError: If the model name is not found in the registry.
    """
    try:
        from vlmeval.config import supported_VLM
    except ImportError:
        raise ImportError(
            "VLMEvalKit is required. Install with: "
            "pip install -e . (from VLMEvalKit repo root)"
        )

    if model_name not in supported_VLM:
        available = [k for k in supported_VLM if _is_video_model(supported_VLM, k)]
        raise KeyError(
            f"Model '{model_name}' not found in supported_VLM. "
            f"Available video models: {available[:20]}..."
        )

    logger.info("Loading model: %s", model_name)
    constructor = supported_VLM[model_name]

    if model_path is not None:
        model = constructor(model_path=model_path)
    else:
        model = constructor()

    logger.info(
        "Model loaded: %s (VIDEO_LLM=%s, INTERLEAVE=%s)",
        model_name,
        getattr(model, "VIDEO_LLM", False),
        getattr(model, "INTERLEAVE", False),
    )
    return model


def _is_video_model(registry: dict, name: str) -> bool:
    """Heuristic check if a model in the registry supports video."""
    try:
        obj = registry[name]
        # Check if partial keywords suggest video
        if hasattr(obj, "keywords"):
            return True
        # Check the name pattern
        video_keywords = ["video", "llava-video", "pllava", "videochat", "llama-vid"]
        return any(kw in name.lower() for kw in video_keywords)
    except Exception:
        return False


def check_model(model_name: str) -> None:
    """Validate a model by loading it and printing its capabilities.

    Equivalent to VLMEvalKit's ``vlmutil check`` command.

    Args:
        model_name: Name of the model to check.
    """
    try:
        from vlmeval.tools import CHECK
        CHECK(model_name)
    except ImportError:
        logger.info("VLMEvalKit not installed; performing basic validation only.")
        from src.models.registry import validate_model
        if validate_model(model_name):
            logger.info("Model '%s' found in known video model registry.", model_name)
        else:
            logger.warning("Model '%s' not recognized.", model_name)
