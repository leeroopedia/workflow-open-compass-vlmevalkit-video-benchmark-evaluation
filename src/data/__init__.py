"""Video dataset configuration and frame extraction."""

from src.data.dataset_config import (
    SUPPORTED_VIDEO_DATASETS,
    list_video_datasets,
    get_dataset_config,
)
from src.data.frames import extract_frames

__all__ = [
    "SUPPORTED_VIDEO_DATASETS",
    "list_video_datasets",
    "get_dataset_config",
    "extract_frames",
]
