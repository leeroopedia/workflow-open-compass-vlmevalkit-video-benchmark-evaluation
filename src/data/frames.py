"""
Video frame extraction utilities.

Extracts frames from video files using either uniform sampling (nframe)
or temporal sampling (fps) strategies, matching VLMEvalKit's
VideoBaseDataset.save_video_frames() behavior.
"""

import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def extract_frames(
    video_path: str,
    output_dir: str,
    nframe: int = 0,
    fps: float = -1.0,
    frame_prefix: str = "frame",
) -> Tuple[List[str], List[int]]:
    """Extract frames from a video file.

    Uses the ``decord`` library for efficient video decoding. Supports two
    mutually exclusive sampling strategies:

    - **nframe**: Extract exactly N uniformly spaced frames.
    - **fps**: Extract frames at a fixed temporal rate.

    This mirrors VLMEvalKit's ``VideoBaseDataset.save_video_frames()`` method.

    Args:
        video_path: Path to the input video file.
        output_dir: Directory to save extracted frame images.
        nframe: Number of frames to uniformly sample. Set to 0 to disable.
        fps: Frames per second for temporal sampling. Set to -1 to disable.
        frame_prefix: Filename prefix for saved frames.

    Returns:
        Tuple of (frame_paths, frame_indices) where frame_paths is a list
        of saved image file paths and frame_indices is the original frame
        numbers in the video.

    Raises:
        ValueError: If both nframe and fps are set, or neither is set.
        FileNotFoundError: If the video file does not exist.
    """
    if nframe > 0 and fps > 0:
        raise ValueError(
            "Only one of 'nframe' or 'fps' can be set. Got nframe=%d, fps=%.2f"
            % (nframe, fps)
        )
    if nframe <= 0 and fps <= 0:
        raise ValueError(
            "One of 'nframe' (>0) or 'fps' (>0) must be set. "
            "Got nframe=%d, fps=%.2f" % (nframe, fps)
        )

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    try:
        from decord import VideoReader, cpu
    except ImportError:
        raise ImportError(
            "decord is required for video frame extraction. "
            "Install with: pip install decord"
        )

    os.makedirs(output_dir, exist_ok=True)

    vr = VideoReader(video_path, ctx=cpu(0))
    total_frames = len(vr)
    video_fps = vr.get_avg_fps()

    if fps > 0:
        # Temporal sampling: extract frames at the given rate
        step = max(1, int(video_fps / fps))
        indices = list(range(0, total_frames, step))
    else:
        # Uniform sampling: extract exactly nframe frames
        if nframe >= total_frames:
            indices = list(range(total_frames))
        else:
            indices = np.linspace(0, total_frames - 1, nframe, dtype=int).tolist()

    logger.debug(
        "Extracting %d frames from %s (total=%d, video_fps=%.1f)",
        len(indices),
        video_path,
        total_frames,
        video_fps,
    )

    frame_paths = []
    for i, idx in enumerate(indices):
        frame = vr[idx].asnumpy()
        frame_path = os.path.join(output_dir, f"{frame_prefix}_{i:06d}.jpg")

        if not os.path.exists(frame_path):
            from PIL import Image
            img = Image.fromarray(frame)
            img.save(frame_path, "JPEG")

        frame_paths.append(frame_path)

    logger.info(
        "Extracted %d frames from %s -> %s",
        len(frame_paths),
        Path(video_path).name,
        output_dir,
    )
    return frame_paths, indices


def get_frame_cache_dir(data_root: Optional[str] = None) -> str:
    """Return the directory used to cache extracted video frames.

    Args:
        data_root: Override for the LMUData root. If None, reads from
            the LMUData environment variable.

    Returns:
        Path to the frame cache directory.
    """
    if data_root is None:
        data_root = os.environ.get("LMUData", os.path.join(os.path.expanduser("~"), "LMUData"))
    return os.path.join(data_root, "frames_cache")
