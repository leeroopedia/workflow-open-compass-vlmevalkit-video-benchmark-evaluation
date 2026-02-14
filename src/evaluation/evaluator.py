"""
Video benchmark evaluation.

Runs dataset-specific evaluation on model predictions, computing metrics
such as accuracy, per-dimension scores, and duration-based breakdowns.

Each video benchmark in VLMEvalKit implements its own ``evaluate()`` method
with specialized scoring logic:
- MVBench: task-type accuracy across 18 video understanding categories
- Video-MME: duration and domain-based accuracy with optional subtitles
- MMBench-Video: multi-dimensional scoring via GPT-4-turbo judge
- MLVU: long video understanding metrics
"""

import logging
import os
from typing import Any, Dict, Optional, Union

import pandas as pd


logger = logging.getLogger(__name__)


def run_evaluation(
    dataset: Any,
    prediction_file: str,
    judge_model: str = "chatgpt-0125",
    judge_nproc: int = 4,
) -> Dict[str, Any]:
    """Run evaluation on model predictions for a video benchmark.

    Calls the dataset's ``evaluate()`` method, which implements
    benchmark-specific scoring logic (exact matching, LLM-based judging,
    per-dimension breakdowns, etc.).

    Args:
        dataset: VideoBaseDataset instance with an evaluate() method.
        prediction_file: Path to the prediction file from inference.
        judge_model: Name of the LLM judge for open-ended scoring
            (e.g., "chatgpt-0125", "gpt-4-turbo", "gpt-4o").
        judge_nproc: Number of parallel threads for judge API calls.

    Returns:
        Dictionary containing evaluation metrics. Structure depends on
        the benchmark type (accuracy, per-dimension scores, etc.).

    Raises:
        FileNotFoundError: If the prediction file does not exist.
        RuntimeError: If evaluation fails.
    """
    if not os.path.exists(prediction_file):
        raise FileNotFoundError(f"Prediction file not found: {prediction_file}")

    dataset_name = getattr(dataset, "dataset_name", "unknown")
    logger.info(
        "Running evaluation: dataset=%s, predictions=%s, judge=%s",
        dataset_name,
        prediction_file,
        judge_model,
    )

    judge_kwargs = {
        "model": judge_model,
        "nproc": judge_nproc,
        "verbose": False,
    }

    result = dataset.evaluate(prediction_file, **judge_kwargs)

    if isinstance(result, pd.DataFrame):
        metrics = _dataframe_to_metrics(result, dataset_name)
    elif isinstance(result, dict):
        metrics = result
    else:
        metrics = {"raw_result": str(result)}

    logger.info("Evaluation complete for %s:", dataset_name)
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            logger.info("  %s: %.2f", key, value)
        elif isinstance(value, dict):
            logger.info("  %s: %s", key, value)

    return metrics


def _dataframe_to_metrics(df: pd.DataFrame, dataset_name: str) -> Dict[str, Any]:
    """Convert an evaluation DataFrame to a flat metrics dictionary.

    Args:
        df: DataFrame returned by dataset.evaluate().
        dataset_name: Dataset name for context.

    Returns:
        Dictionary of metric name -> value pairs.
    """
    metrics: Dict[str, Any] = {"dataset": dataset_name}

    if "Overall" in df.columns:
        metrics["overall_accuracy"] = df["Overall"].iloc[0]

    # Extract per-category/dimension scores
    for col in df.columns:
        if col not in ("Overall", "split"):
            values = df[col].dropna()
            if len(values) > 0:
                metrics[col] = values.iloc[0] if len(values) == 1 else values.tolist()

    return metrics


def list_judge_models() -> list:
    """Return available LLM judge model names.

    Returns:
        List of judge model identifier strings.
    """
    return [
        "chatgpt-0125",       # GPT-3.5-turbo-0125
        "gpt-4-0125",         # GPT-4-0125-preview
        "gpt-4-turbo",        # GPT-4-turbo (for MMBench-Video)
        "gpt-4o",             # GPT-4o-2024-05-13
    ]
