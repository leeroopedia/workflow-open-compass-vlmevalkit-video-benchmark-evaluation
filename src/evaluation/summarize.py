"""
Results summarization and aggregation.

Aggregates scores across multiple models and benchmarks into comparison
tables, matching VLMEvalKit's scripts/summarize.py functionality.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd


logger = logging.getLogger(__name__)


def get_score(
    model: str,
    dataset: str,
    work_dir: str = "outputs",
) -> Dict[str, Any]:
    """Load evaluation scores for a single model-dataset pair.

    Searches for result files in the work directory using VLMEvalKit's
    naming conventions (_acc.csv, _score.json, _score.csv).

    Args:
        model: Model name.
        dataset: Dataset name.
        work_dir: Directory containing evaluation results.

    Returns:
        Dictionary of metric names to values.
    """
    base_name = f"{model}_{dataset}"
    score_files = [
        (os.path.join(work_dir, f"{base_name}_acc.csv"), "csv"),
        (os.path.join(work_dir, f"{base_name}_score.json"), "json"),
        (os.path.join(work_dir, f"{base_name}_score.csv"), "csv"),
    ]

    for fpath, fmt in score_files:
        if os.path.exists(fpath):
            logger.debug("Loading scores from %s", fpath)
            return _load_score_file(fpath, fmt)

    logger.warning("No score file found for %s / %s in %s", model, dataset, work_dir)
    return {}


def _load_score_file(path: str, fmt: str) -> Dict[str, Any]:
    """Load a score file into a dictionary.

    Args:
        path: File path.
        fmt: File format ("csv" or "json").

    Returns:
        Dictionary of scores.
    """
    if fmt == "json":
        import json
        with open(path, "r") as f:
            return json.load(f)
    elif fmt == "csv":
        df = pd.read_csv(path)
        if len(df) == 0:
            return {}
        return df.iloc[0].to_dict()
    return {}


def summarize_results(
    models: List[str],
    datasets: List[str],
    work_dir: str = "outputs",
    output_file: Optional[str] = None,
) -> pd.DataFrame:
    """Generate a comparison table across models and datasets.

    Creates a summary DataFrame where rows are models and columns are
    datasets, with each cell containing the primary score metric.

    Args:
        models: List of model names.
        datasets: List of dataset names.
        work_dir: Directory containing evaluation results.
        output_file: Optional path to save the summary CSV.

    Returns:
        DataFrame with models as rows and datasets as columns.
    """
    records = []
    for model in models:
        row = {"model": model}
        for dataset in datasets:
            scores = get_score(model, dataset, work_dir)
            primary_score = _extract_primary_score(scores)
            row[dataset] = primary_score
        records.append(row)

    df = pd.DataFrame(records)
    df = df.set_index("model")

    if output_file:
        df.to_csv(output_file)
        logger.info("Summary table saved to %s", output_file)

    _print_table(df)
    return df


def _extract_primary_score(scores: Dict[str, Any]) -> Optional[float]:
    """Extract the primary metric from a scores dictionary.

    Looks for common metric keys in priority order.

    Args:
        scores: Dictionary of metric name -> value.

    Returns:
        Primary score value, or None if not found.
    """
    priority_keys = [
        "overall_accuracy",
        "Overall",
        "overall",
        "accuracy",
        "acc",
        "score",
    ]
    for key in priority_keys:
        if key in scores:
            val = scores[key]
            if isinstance(val, (int, float)):
                return round(val, 2)
    # Fall back to first numeric value
    for val in scores.values():
        if isinstance(val, (int, float)):
            return round(val, 2)
    return None


def _print_table(df: pd.DataFrame) -> None:
    """Pretty-print a summary DataFrame to the console.

    Args:
        df: Summary DataFrame.
    """
    try:
        from tabulate import tabulate
        print("\n" + tabulate(df, headers="keys", tablefmt="grid", floatfmt=".2f"))
    except ImportError:
        print("\n" + df.to_string())
