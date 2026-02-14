"""
Video dataset configuration registry.

Mirrors VLMEvalKit's video_dataset_config.py which maps dataset configuration
names (e.g., "MVBench_8frame") to partially-applied dataset constructors.

Each entry specifies:
- The dataset class to use
- Frame sampling parameters (nframe or fps)
- Whether pack mode is enabled
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional


logger = logging.getLogger(__name__)


@dataclass
class VideoDatasetConfig:
    """Configuration for a video benchmark dataset.

    Attributes:
        name: Configuration name (e.g., "MVBench_8frame").
        dataset_class: VLMEvalKit dataset class name (e.g., "MVBench").
        dataset_name: Internal dataset identifier passed to constructor.
        nframe: Number of frames to uniformly sample from each video.
        fps: Frames per second for temporal sampling.
        pack: Whether to pack multiple questions per video into one query.
        use_subtitle: Whether to include subtitle text (Video-MME specific).
        description: Human-readable description of this configuration.
    """

    name: str
    dataset_class: str
    dataset_name: str
    nframe: int = 0
    fps: float = -1.0
    pack: bool = False
    use_subtitle: bool = False
    description: str = ""


# Registry of pre-defined video dataset configurations.
# Mirrors supported_video_datasets from vlmeval/dataset/video_dataset_config.py.
SUPPORTED_VIDEO_DATASETS: Dict[str, VideoDatasetConfig] = {
    # MVBench configurations
    "MVBench_8frame": VideoDatasetConfig(
        name="MVBench_8frame",
        dataset_class="MVBench",
        dataset_name="MVBench",
        nframe=8,
        description="MVBench video MCQ benchmark with 8 uniformly sampled frames",
    ),
    "MVBench_64frame": VideoDatasetConfig(
        name="MVBench_64frame",
        dataset_class="MVBench",
        dataset_name="MVBench",
        nframe=64,
        description="MVBench with 64 frames for higher temporal resolution",
    ),
    "MVBench_MP4_8frame": VideoDatasetConfig(
        name="MVBench_MP4_8frame",
        dataset_class="MVBench_MP4",
        dataset_name="MVBench_MP4",
        nframe=8,
        description="MVBench MP4 variant with 8 frames",
    ),

    # Video-MME configurations
    "Video-MME_8frame": VideoDatasetConfig(
        name="Video-MME_8frame",
        dataset_class="VideoMME",
        dataset_name="Video-MME",
        nframe=8,
        description="Video-MME benchmark with 8 frames, no subtitles",
    ),
    "Video-MME_64frame": VideoDatasetConfig(
        name="Video-MME_64frame",
        dataset_class="VideoMME",
        dataset_name="Video-MME",
        nframe=64,
        description="Video-MME with 64 frames for dense sampling",
    ),
    "Video-MME_1fps": VideoDatasetConfig(
        name="Video-MME_1fps",
        dataset_class="VideoMME",
        dataset_name="Video-MME",
        fps=1.0,
        description="Video-MME with 1 frame per second temporal sampling",
    ),
    "Video-MME_1fps_subs": VideoDatasetConfig(
        name="Video-MME_1fps_subs",
        dataset_class="VideoMME",
        dataset_name="Video-MME",
        fps=1.0,
        use_subtitle=True,
        description="Video-MME at 1fps with subtitle text included in prompts",
    ),
    "Video-MME_0.5fps_subs": VideoDatasetConfig(
        name="Video-MME_0.5fps_subs",
        dataset_class="VideoMME",
        dataset_name="Video-MME",
        fps=0.5,
        use_subtitle=True,
        description="Video-MME at 0.5fps with subtitles",
    ),

    # MMBench-Video configurations
    "MMBench_Video_8frame_nopack": VideoDatasetConfig(
        name="MMBench_Video_8frame_nopack",
        dataset_class="MMBenchVideo",
        dataset_name="MMBench-Video",
        nframe=8,
        pack=False,
        description="MMBench-Video with 8 frames, one question per query",
    ),
    "MMBench_Video_8frame_pack": VideoDatasetConfig(
        name="MMBench_Video_8frame_pack",
        dataset_class="MMBenchVideo",
        dataset_name="MMBench-Video",
        nframe=8,
        pack=True,
        description="MMBench-Video with 8 frames, questions packed per video",
    ),
    "MMBench_Video_16frame_nopack": VideoDatasetConfig(
        name="MMBench_Video_16frame_nopack",
        dataset_class="MMBenchVideo",
        dataset_name="MMBench-Video",
        nframe=16,
        pack=False,
        description="MMBench-Video with 16 frames, one question per query",
    ),

    # LongVideoBench configurations
    "LongVideoBench_8frame": VideoDatasetConfig(
        name="LongVideoBench_8frame",
        dataset_class="LongVideoBench",
        dataset_name="LongVideoBench",
        nframe=8,
        description="LongVideoBench for long video understanding with 8 frames",
    ),
    "LongVideoBench_64frame": VideoDatasetConfig(
        name="LongVideoBench_64frame",
        dataset_class="LongVideoBench",
        dataset_name="LongVideoBench",
        nframe=64,
        description="LongVideoBench with 64 frames for better coverage",
    ),

    # MLVU configurations
    "MLVU_8frame": VideoDatasetConfig(
        name="MLVU_8frame",
        dataset_class="MLVU",
        dataset_name="MLVU",
        nframe=8,
        description="MLVU long video understanding benchmark with 8 frames",
    ),
    "MLVU_64frame": VideoDatasetConfig(
        name="MLVU_64frame",
        dataset_class="MLVU",
        dataset_name="MLVU",
        nframe=64,
        description="MLVU with 64 frames for longer context",
    ),

    # TempCompass configurations
    "TempCompass_8frame": VideoDatasetConfig(
        name="TempCompass_8frame",
        dataset_class="TempCompass",
        dataset_name="TempCompass",
        nframe=8,
        description="TempCompass temporal reasoning benchmark with 8 frames",
    ),
    "TempCompass_16frame": VideoDatasetConfig(
        name="TempCompass_16frame",
        dataset_class="TempCompass",
        dataset_name="TempCompass",
        nframe=16,
        description="TempCompass with 16 frames",
    ),
}


def list_video_datasets() -> List[str]:
    """Return all available video dataset configuration names.

    Returns:
        Sorted list of dataset config names.
    """
    return sorted(SUPPORTED_VIDEO_DATASETS.keys())


def get_dataset_config(name: str) -> Optional[VideoDatasetConfig]:
    """Look up a dataset configuration by name.

    Args:
        name: Dataset configuration name (e.g., "MVBench_8frame").

    Returns:
        VideoDatasetConfig if found, None otherwise.
    """
    config = SUPPORTED_VIDEO_DATASETS.get(name)
    if config is None:
        logger.warning(
            "Dataset config '%s' not found. Available: %s",
            name,
            list_video_datasets(),
        )
    return config
