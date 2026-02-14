#!/usr/bin/env python3
"""
List available video benchmarks and models.

Prints detailed information about the supported video dataset configurations
and video-capable models in the registry.

Usage:
    python scripts/list_benchmarks.py
    python scripts/list_benchmarks.py --datasets
    python scripts/list_benchmarks.py --models
    python scripts/list_benchmarks.py --help
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset_config import SUPPORTED_VIDEO_DATASETS, list_video_datasets
from src.models.registry import VIDEO_MODELS, MULTIMODAL_VIDEO_MODELS, list_video_models


def print_datasets() -> None:
    """Print all available video dataset configurations."""
    print("=" * 72)
    print("Available Video Dataset Configurations")
    print("=" * 72)
    print()

    # Group by benchmark family
    families: dict = {}
    for name, config in SUPPORTED_VIDEO_DATASETS.items():
        family = config.dataset_class
        if family not in families:
            families[family] = []
        families[family].append(config)

    for family, configs in sorted(families.items()):
        print(f"  {family}:")
        for cfg in configs:
            frame_info = f"nframe={cfg.nframe}" if cfg.nframe > 0 else f"fps={cfg.fps}"
            extras = []
            if cfg.pack:
                extras.append("pack")
            if cfg.use_subtitle:
                extras.append("subtitles")
            extra_str = f" [{', '.join(extras)}]" if extras else ""
            print(f"    - {cfg.name:<40s} {frame_info}{extra_str}")
        print()


def print_models() -> None:
    """Print all known video-capable models."""
    print("=" * 72)
    print("Known Video-Capable Models")
    print("=" * 72)
    print()

    print("  Dedicated Video Models:")
    for name, info in sorted(VIDEO_MODELS.items()):
        print(f"    - {name:<30s} {info.description}")
    print()

    print("  Multi-Modal Models with Video Support:")
    for name, desc in sorted(MULTIMODAL_VIDEO_MODELS.items()):
        print(f"    - {name:<30s} {desc}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--datasets", action="store_true",
        help="Show only dataset configurations",
    )
    parser.add_argument(
        "--models", action="store_true",
        help="Show only model information",
    )
    args = parser.parse_args()

    if args.datasets:
        print_datasets()
    elif args.models:
        print_models()
    else:
        print_models()
        print_datasets()


if __name__ == "__main__":
    main()
