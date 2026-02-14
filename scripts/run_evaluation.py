#!/usr/bin/env python3
"""
Run end-to-end video benchmark evaluation.

Full pipeline: load model, configure dataset, run inference, evaluate, and
summarize results. Wraps VLMEvalKit's run.py with a focused interface for
video benchmarks.

Usage:
    python scripts/run_evaluation.py --config config/default.yaml
    python scripts/run_evaluation.py --model Video-LLaVA-7B --dataset MVBench_8frame
    python scripts/run_evaluation.py --model GPT4o --dataset Video-MME_1fps_subs --mode eval
    python scripts/run_evaluation.py --help
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.env import load_env, setup_logging
from src.utils.config import load_config, get_config_value
from src.models.registry import validate_model
from src.data.dataset_config import get_dataset_config, list_video_datasets

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Model name (overrides config file)",
    )
    parser.add_argument(
        "--dataset", type=str, default=None,
        help="Dataset config name, e.g. MVBench_8frame (overrides config file)",
    )
    parser.add_argument(
        "--work-dir", type=str, default=None,
        help="Output directory for results (overrides config file)",
    )
    parser.add_argument(
        "--mode", type=str, choices=["all", "infer", "eval"],
        default=None,
        help="Pipeline mode: all=infer+eval, infer=inference only, eval=evaluation only",
    )
    parser.add_argument(
        "--judge-model", type=str, default=None,
        help="LLM judge model for evaluation scoring",
    )
    parser.add_argument(
        "--api-nproc", type=int, default=None,
        help="Number of parallel API threads",
    )
    parser.add_argument(
        "--nframe", type=int, default=None,
        help="Override number of frames to sample",
    )
    parser.add_argument(
        "--fps", type=float, default=None,
        help="Override frames per second for temporal sampling",
    )
    parser.add_argument(
        "--use-vllm", action="store_true",
        help="Enable vLLM acceleration",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable verbose output",
    )
    parser.add_argument(
        "--reuse", action="store_true",
        help="Reuse existing prediction files",
    )
    parser.add_argument(
        "--list-models", action="store_true",
        help="Print available video models and exit",
    )
    parser.add_argument(
        "--list-datasets", action="store_true",
        help="Print available video datasets and exit",
    )
    return parser.parse_args()


def main() -> None:
    """Run the video benchmark evaluation pipeline."""
    args = parse_args()
    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    # Handle list commands
    if args.list_models:
        from src.models.registry import list_video_models
        print("Available video-capable models:")
        for name in list_video_models():
            print(f"  - {name}")
        return

    if args.list_datasets:
        print("Available video dataset configurations:")
        for name in list_video_datasets():
            config = get_dataset_config(name)
            desc = config.description if config else ""
            print(f"  - {name}: {desc}")
        return

    # Load configuration
    config = {}
    if os.path.exists(args.config):
        config = load_config(args.config)
    else:
        logger.warning("Config file not found: %s. Using defaults.", args.config)

    # Apply CLI overrides
    model_name = args.model or get_config_value(config, "model.name", "Video-LLaVA-7B")
    dataset_name = args.dataset or get_config_value(config, "dataset.name", "MVBench_8frame")
    work_dir = args.work_dir or get_config_value(config, "inference.work_dir", "outputs")
    mode = args.mode or get_config_value(config, "evaluation.mode", "all")
    judge_model = args.judge_model or get_config_value(config, "evaluation.judge_model", "chatgpt-0125")
    api_nproc = args.api_nproc or get_config_value(config, "inference.api_nproc", 4)
    use_vllm = args.use_vllm or get_config_value(config, "inference.use_vllm", False)

    # Load environment
    load_env()

    logger.info("=" * 60)
    logger.info("Video Benchmark Evaluation Pipeline")
    logger.info("=" * 60)
    logger.info("Model:   %s", model_name)
    logger.info("Dataset: %s", dataset_name)
    logger.info("Mode:    %s", mode)
    logger.info("Output:  %s", work_dir)
    logger.info("=" * 60)

    # Validate model selection
    validate_model(model_name)

    # Validate dataset selection
    ds_config = get_dataset_config(dataset_name)
    if ds_config:
        logger.info(
            "Dataset config: class=%s, nframe=%d, fps=%.1f, pack=%s",
            ds_config.dataset_class,
            ds_config.nframe,
            ds_config.fps,
            ds_config.pack,
        )

    # Build dataset
    from src.inference.engine import build_dataset_for_inference
    dataset = build_dataset_for_inference(
        dataset_name=dataset_name,
        nframe=args.nframe or 0,
        fps=args.fps or -1.0,
    )

    # Load model
    from src.models.loader import load_model
    model = load_model(model_name)

    pred_file = None

    # Run inference
    if mode in ("all", "infer"):
        logger.info("--- Step 4: Running Video Inference ---")
        from src.inference.engine import run_video_inference
        pred_file = run_video_inference(
            model=model,
            model_name=model_name,
            dataset=dataset,
            work_dir=work_dir,
            api_nproc=api_nproc,
            use_vllm=use_vllm,
            verbose=args.verbose,
        )
        logger.info("Predictions saved to: %s", pred_file)

    # Run evaluation
    if mode in ("all", "eval"):
        logger.info("--- Step 5: Running Video Evaluation ---")
        if pred_file is None:
            # Look for existing prediction file
            pred_file = os.path.join(work_dir, f"{model_name}_{dataset_name}.xlsx")
            if not os.path.exists(pred_file):
                logger.error("No prediction file found. Run inference first (--mode all or --mode infer).")
                sys.exit(1)

        from src.evaluation.evaluator import run_evaluation
        metrics = run_evaluation(
            dataset=dataset,
            prediction_file=pred_file,
            judge_model=judge_model,
            judge_nproc=api_nproc,
        )

        # Summarize
        logger.info("--- Step 6: Results Summary ---")
        from src.evaluation.summarize import summarize_results
        summary = summarize_results(
            models=[model_name],
            datasets=[dataset_name],
            work_dir=work_dir,
            output_file=os.path.join(work_dir, "summary.csv"),
        )

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()
