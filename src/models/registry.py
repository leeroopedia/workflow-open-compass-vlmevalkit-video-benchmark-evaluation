"""
Video model registry.

Maintains a catalog of known video-capable VLMs supported by VLMEvalKit,
with metadata about each model's capabilities and default configurations.

This registry mirrors the video_models dict from vlmeval/config.py and is
used to validate user selections before launching expensive inference runs.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional


logger = logging.getLogger(__name__)


@dataclass
class ModelInfo:
    """Metadata about a registered video-capable model.

    Attributes:
        name: Display name used in VLMEvalKit's supported_VLM registry.
        model_path: HuggingFace model ID or local path to weights.
        video_llm: Whether the model natively processes video (vs. frame images).
        interleave: Whether the model supports interleaved image-text input.
        allowed_types: Input types the model accepts.
        description: Short human-readable description.
    """

    name: str
    model_path: str
    video_llm: bool = True
    interleave: bool = False
    allowed_types: List[str] = field(default_factory=lambda: ["text", "image", "video"])
    description: str = ""


# Known video-capable models from VLMEvalKit's config.py video_models dict.
# These entries mirror the registry so users can discover available models
# without installing all model-specific dependencies.
VIDEO_MODELS: Dict[str, ModelInfo] = {
    "Video-LLaVA-7B": ModelInfo(
        name="Video-LLaVA-7B",
        model_path="LanguageBind/Video-LLaVA-7B",
        description="Video-LLaVA 7B parameter model for video understanding",
    ),
    "VideoChat2-HD": ModelInfo(
        name="VideoChat2-HD",
        model_path="OpenGVLab/VideoChat2-HD",
        description="VideoChat2 HD model with improved video comprehension",
    ),
    "Chat-UniVi-7B": ModelInfo(
        name="Chat-UniVi-7B",
        model_path="Chat-UniVi/Chat-UniVi-7B",
        description="Chat-UniVi 7B unified visual model",
    ),
    "PLLaVA-7B": ModelInfo(
        name="PLLaVA-7B",
        model_path="ermu2001/pllava-7b",
        description="PLLaVA 7B pooling-based video LLM",
    ),
    "PLLaVA-13B": ModelInfo(
        name="PLLaVA-13B",
        model_path="ermu2001/pllava-13b",
        description="PLLaVA 13B pooling-based video LLM",
    ),
    "PLLaVA-34B": ModelInfo(
        name="PLLaVA-34B",
        model_path="ermu2001/pllava-34b",
        description="PLLaVA 34B pooling-based video LLM",
    ),
    "LLaMA-VID-7B": ModelInfo(
        name="LLaMA-VID-7B",
        model_path="YanweiLi/llama-vid-7b-full-224-video-fps-1",
        description="LLaMA-VID 7B with 1fps video encoding",
    ),
    "Video-ChatGPT": ModelInfo(
        name="Video-ChatGPT",
        model_path="MBZUAI/Video-ChatGPT",
        description="Video-ChatGPT multimodal model",
    ),
}

# Multi-modal models that also support video input
MULTIMODAL_VIDEO_MODELS: Dict[str, str] = {
    "InternVL2-8B": "InternVL2 8B with video support",
    "Qwen2-VL-7B-Instruct": "Qwen2-VL 7B instruction-tuned model",
    "GPT4o": "OpenAI GPT-4o with video understanding (API)",
    "LLaVA-Video-7B": "LLaVA-Video specialized for video tasks",
}


def list_video_models() -> List[str]:
    """Return names of all known video-capable models.

    Returns:
        Sorted list of model name strings.
    """
    all_models = list(VIDEO_MODELS.keys()) + list(MULTIMODAL_VIDEO_MODELS.keys())
    return sorted(all_models)


def get_model_info(model_name: str) -> Optional[ModelInfo]:
    """Look up metadata for a model by name.

    Args:
        model_name: Model name as it appears in the VLMEvalKit registry.

    Returns:
        ModelInfo dataclass if found, None otherwise.
    """
    return VIDEO_MODELS.get(model_name)


def validate_model(model_name: str) -> bool:
    """Check whether a model name is recognized as video-capable.

    Args:
        model_name: Name to validate.

    Returns:
        True if the model is in the known video model list.
    """
    known = set(VIDEO_MODELS.keys()) | set(MULTIMODAL_VIDEO_MODELS.keys())
    if model_name in known:
        return True

    logger.warning(
        "Model '%s' not in known video model registry. "
        "It may still work if registered in your VLMEvalKit installation.",
        model_name,
    )
    return False
