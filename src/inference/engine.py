"""
Video inference engine.

Orchestrates the video inference pipeline: loads the dataset, builds prompts
with extracted video frames, runs model predictions, and saves results.

This wraps VLMEvalKit's ``infer_data_job_video()`` with additional
configuration management and progress tracking.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def run_video_inference(
    model: Any,
    model_name: str,
    dataset: Any,
    work_dir: str,
    api_nproc: int = 4,
    use_vllm: bool = False,
    verbose: bool = False,
) -> str:
    """Run video inference using VLMEvalKit's inference engine.

    Delegates to ``infer_data_job_video()`` from VLMEvalKit, which handles:
    - Video frame extraction at the configured sampling rate
    - Prompt construction per sample
    - Distributed inference across GPUs
    - Checkpoint saving and result merging

    Args:
        model: Instantiated VLM model object.
        model_name: Model name string for file naming.
        dataset: VideoBaseDataset instance with configured frame sampling.
        work_dir: Output directory for prediction files.
        api_nproc: Number of parallel threads for API-based models.
        use_vllm: Whether to use vLLM backend for inference acceleration.
        verbose: Whether to enable verbose logging during inference.

    Returns:
        Path to the generated prediction file.

    Raises:
        ImportError: If VLMEvalKit is not installed.
        RuntimeError: If inference fails.
    """
    try:
        from vlmeval.inference_video import infer_data_job_video
    except ImportError:
        raise ImportError(
            "VLMEvalKit is required for inference. "
            "Install with: pip install -e . (from VLMEvalKit repo root)"
        )

    os.makedirs(work_dir, exist_ok=True)

    dataset_name = getattr(dataset, "dataset_name", "unknown")
    result_file_name = f"{model_name}_{dataset_name}"

    logger.info(
        "Starting video inference: model=%s, dataset=%s, work_dir=%s",
        model_name,
        dataset_name,
        work_dir,
    )
    logger.info(
        "Frame config: nframe=%s, fps=%s, pack=%s",
        getattr(dataset, "nframe", "N/A"),
        getattr(dataset, "fps", "N/A"),
        getattr(dataset, "pack", False),
    )

    model = infer_data_job_video(
        model=model,
        work_dir=work_dir,
        model_name=model_name,
        dataset=dataset,
        result_file_name=result_file_name,
        verbose=verbose,
        api_nproc=api_nproc,
        use_vllm=use_vllm,
    )

    # Determine the output file path
    pred_file = _find_prediction_file(work_dir, result_file_name)
    logger.info("Inference complete. Predictions saved to: %s", pred_file)
    return pred_file


def _find_prediction_file(work_dir: str, result_file_name: str) -> str:
    """Locate the prediction output file in the work directory.

    VLMEvalKit saves predictions in .xlsx, .csv, or .tsv format depending
    on the dataset type.

    Args:
        work_dir: Directory to search.
        result_file_name: Base filename to match.

    Returns:
        Path to the prediction file.
    """
    for ext in [".xlsx", ".csv", ".tsv", ".pkl"]:
        candidate = os.path.join(work_dir, result_file_name + ext)
        if os.path.exists(candidate):
            return candidate

    # Fall back to glob matching
    matches = list(Path(work_dir).glob(f"{result_file_name}*"))
    if matches:
        return str(matches[0])

    return os.path.join(work_dir, result_file_name + ".xlsx")


def build_dataset_for_inference(
    dataset_name: str,
    nframe: int = 0,
    fps: float = -1.0,
    pack: bool = False,
) -> Any:
    """Build a video dataset instance using VLMEvalKit's registry.

    Args:
        dataset_name: Name matching a key in supported_video_datasets
            (e.g., "MVBench_8frame").
        nframe: Override frame count (0 = use config default).
        fps: Override fps (-1 = use config default).
        pack: Override pack mode.

    Returns:
        Instantiated VideoBaseDataset subclass.

    Raises:
        ImportError: If VLMEvalKit is not installed.
        KeyError: If dataset_name is not found.
    """
    try:
        from vlmeval.dataset.video_dataset_config import supported_video_datasets
    except ImportError:
        raise ImportError(
            "VLMEvalKit is required. "
            "Install with: pip install -e . (from VLMEvalKit repo root)"
        )

    if dataset_name not in supported_video_datasets:
        available = sorted(supported_video_datasets.keys())
        raise KeyError(
            f"Dataset '{dataset_name}' not found. "
            f"Available: {available[:20]}..."
        )

    constructor = supported_video_datasets[dataset_name]
    dataset = constructor()

    # Apply overrides if provided
    if nframe > 0:
        dataset.nframe = nframe
    if fps > 0:
        dataset.fps = fps
    dataset.pack = pack

    logger.info(
        "Built dataset: %s (nframe=%s, fps=%s, pack=%s)",
        dataset_name,
        dataset.nframe,
        dataset.fps,
        dataset.pack,
    )
    return dataset
