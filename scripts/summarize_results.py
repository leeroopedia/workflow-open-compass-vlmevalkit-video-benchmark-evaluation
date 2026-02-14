#!/usr/bin/env python3
"""
Summarize evaluation results across models and benchmarks.

Reads result files from the output directory and generates a comparison
table. Supports filtering by model and dataset names.

Usage:
    python scripts/summarize_results.py --work-dir outputs
    python scripts/summarize_results.py --models Video-LLaVA-7B PLLaVA-7B --datasets MVBench Video-MME
    python scripts/summarize_results.py --work-dir outputs --output results_table.csv
    python scripts/summarize_results.py --help
"""

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.env import setup_logging

logger = logging.getLogger(__name__)


def discover_results(work_dir: str):
    """Discover available result files in the work directory.

    Scans for files matching VLMEvalKit's result naming conventions
    ({model}_{dataset}_acc.csv, _score.json, etc.) and extracts the
    model and dataset names.

    Args:
        work_dir: Directory to scan.

    Returns:
        Tuple of (models, datasets) as sorted lists of unique names.
    """
    models = set()
    datasets = set()

    suffixes = ["_acc.csv", "_score.json", "_score.csv"]
    for entry in Path(work_dir).iterdir():
        if not entry.is_file():
            continue
        name = entry.name
        for suffix in suffixes:
            if name.endswith(suffix):
                base = name[: -len(suffix)]
                # Split on first underscore after model name
                # This is a heuristic; model names can contain underscores
                parts = base.split("_", 1)
                if len(parts) == 2:
                    models.add(parts[0])
                    datasets.add(parts[1])
                break

    return sorted(models), sorted(datasets)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--work-dir", type=str, default="outputs",
        help="Directory containing evaluation results (default: outputs)",
    )
    parser.add_argument(
        "--models", nargs="+", default=None,
        help="Model names to include (default: all found)",
    )
    parser.add_argument(
        "--datasets", nargs="+", default=None,
        help="Dataset names to include (default: all found)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output CSV file path",
    )
    args = parser.parse_args()

    setup_logging()

    if not os.path.isdir(args.work_dir):
        logger.error("Work directory not found: %s", args.work_dir)
        sys.exit(1)

    # Auto-discover if not specified
    if args.models is None or args.datasets is None:
        found_models, found_datasets = discover_results(args.work_dir)
        models = args.models or found_models
        datasets = args.datasets or found_datasets
    else:
        models = args.models
        datasets = args.datasets

    if not models or not datasets:
        logger.warning("No results found in %s", args.work_dir)
        return

    logger.info("Summarizing: %d models x %d datasets", len(models), len(datasets))

    from src.evaluation.summarize import summarize_results
    output_file = args.output or os.path.join(args.work_dir, "summary.csv")
    summarize_results(
        models=models,
        datasets=datasets,
        work_dir=args.work_dir,
        output_file=output_file,
    )


if __name__ == "__main__":
    main()
