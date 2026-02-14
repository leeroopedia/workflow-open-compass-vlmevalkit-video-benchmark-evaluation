# Video Benchmark Evaluation with VLMEvalKit

> Evaluate Vision-Language Models on video understanding benchmarks (MVBench, Video-MME, MMBench-Video, and more) using OpenCompass VLMEvalKit's video inference pipeline.

## Overview

### What is this?

This workflow automates the process of evaluating how well Vision-Language Models understand video content. It takes a model and a video benchmark, extracts frames from test videos, feeds them through the model, and scores the model's answers against ground truth to produce accuracy metrics.

### Why use this?

Setting up video VLM evaluation manually involves coordinating dataset downloads, frame extraction parameters, model-specific prompt formats, distributed inference, and benchmark-specific scoring logic. This workflow handles all of that through a single configuration-driven pipeline, so you can focus on choosing which models and benchmarks to evaluate rather than fighting with infrastructure.

### When to use this?

Use this workflow when you need to:
- Benchmark a video-capable VLM against standard video understanding datasets
- Compare multiple models across the same set of video benchmarks
- Evaluate temporal reasoning, action recognition, or long-video understanding capabilities

**Example use cases:**
- Evaluating a fine-tuned video model on MVBench to measure action understanding accuracy
- Comparing GPT-4o vs. open-source video models on Video-MME with subtitles enabled
- Running MLVU and LongVideoBench to test long-video comprehension with different frame counts

---

## Quick Start

### Prerequisites

- Python 3.10+
- [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) installed (`pip install -e .` from repo root)
- GPU with sufficient VRAM for your chosen model (7B models need ~16GB, 34B models need ~80GB)
- Storage for video datasets (~10-100GB depending on benchmark)
- OpenAI API key (for LLM-based judge scoring on some benchmarks)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-open-compass-vlmevalkit-video-benchmark-evaluation.git
cd workflow-open-compass-vlmevalkit-video-benchmark-evaluation
pip install -r requirements.txt
```

Set up your environment file with API keys:

```bash
cp .env.example .env
# Edit .env to add your OPENAI_API_KEY (needed for judge-based evaluation)
```

### Basic Usage

```bash
# Run full evaluation with default config (Video-LLaVA-7B on MVBench)
python scripts/run_evaluation.py --config config/default.yaml

# Evaluate a specific model on a specific benchmark
python scripts/run_evaluation.py --model Video-LLaVA-7B --dataset MVBench_8frame

# Run with Video-MME at 1fps with subtitles
python scripts/run_evaluation.py --model GPT4o --dataset Video-MME_1fps_subs

# Run inference only (skip evaluation)
python scripts/run_evaluation.py --model PLLaVA-7B --dataset MLVU_64frame --mode infer

# List available models and datasets
python scripts/list_benchmarks.py
```

---

## Project Structure

```
workflow-open-compass-vlmevalkit-video-benchmark-evaluation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default evaluation parameters
├── src/
│   ├── __init__.py
│   ├── data/                     # Dataset configuration and frame extraction
│   │   ├── __init__.py
│   │   ├── dataset_config.py     # Video dataset registry (mirrors VLMEvalKit)
│   │   └── frames.py            # Frame extraction (nframe/fps sampling)
│   ├── models/                   # Model registry and loading
│   │   ├── __init__.py
│   │   ├── registry.py          # Known video-capable models catalog
│   │   └── loader.py            # Model instantiation from VLMEvalKit
│   ├── inference/                # Video inference engine
│   │   ├── __init__.py
│   │   └── engine.py            # Wraps VLMEvalKit's infer_data_job_video()
│   ├── evaluation/               # Scoring and result analysis
│   │   ├── __init__.py
│   │   ├── evaluator.py         # Benchmark-specific evaluation dispatch
│   │   └── summarize.py         # Cross-model/benchmark result tables
│   └── utils/                    # Environment and config utilities
│       ├── __init__.py
│       ├── env.py               # .env loading, LMUData path setup
│       └── config.py            # YAML config loading with overrides
├── scripts/
│   ├── run_evaluation.py         # Main entry point for full pipeline
│   ├── list_benchmarks.py        # Print available models and datasets
│   └── summarize_results.py      # Aggregate results into comparison tables
└── tests/
    ├── __init__.py
    └── test_config.py            # Tests for config and registry modules
```

**Why this structure?** This is an evaluation/benchmarking workflow with three distinct phases: data preparation, inference, and scoring. The `src/` layout mirrors these phases (`data/`, `inference/`, `evaluation/`) so each concern is isolated. The `models/` module handles the cross-cutting concern of model selection. Scripts in `scripts/` serve as entry points that compose these modules.

---

## Configuration

The pipeline is configured via YAML files in `config/` and/or command-line flags. CLI flags take precedence over the config file.

### Key Parameters

| Parameter | CLI Flag | Config Key | Default | Description |
|-----------|----------|------------|---------|-------------|
| Model | `--model` | `model.name` | `Video-LLaVA-7B` | Model name from VLMEvalKit registry |
| Dataset | `--dataset` | `dataset.name` | `MVBench_8frame` | Dataset config name (includes frame settings) |
| Work dir | `--work-dir` | `inference.work_dir` | `outputs` | Output directory for predictions and results |
| Mode | `--mode` | `evaluation.mode` | `all` | `all`, `infer`, or `eval` |
| Judge model | `--judge-model` | `evaluation.judge_model` | `chatgpt-0125` | LLM judge for open-ended evaluation |
| API threads | `--api-nproc` | `inference.api_nproc` | `4` | Parallel threads for API model inference |
| Frame count | `--nframe` | `frame_sampling.nframe` | Dataset default | Override uniform frame sampling count |
| FPS | `--fps` | `frame_sampling.fps` | Dataset default | Override temporal frame rate |

### Frame Sampling

Video benchmarks require choosing how to sample frames from each video. Two strategies are available:

- **`nframe`** (uniform): Extract exactly N frames, evenly spaced across the video duration. Use for fixed-budget evaluation.
- **`fps`** (temporal): Extract frames at a constant rate (e.g., 1 frame/second). Better for long videos where temporal density matters.

Only one strategy can be active. The dataset config name encodes the default (e.g., `MVBench_8frame` uses nframe=8, `Video-MME_1fps` uses fps=1.0).

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Install VLMEvalKit and set up environment

```bash
# Clone VLMEvalKit
git clone https://github.com/open-compass/VLMEvalKit.git
cd VLMEvalKit && pip install -e . && cd ..

# Create .env with API keys
echo "OPENAI_API_KEY=sk-your-key-here" > .env
```

#### 2. Select a video-capable model

```bash
# List available models
python scripts/list_benchmarks.py --models
```

Dedicated video models: Video-LLaVA-7B, VideoChat2-HD, PLLaVA-7B/13B/34B, LLaMA-VID-7B.
Multi-modal models with video support: InternVL2-8B, Qwen2-VL-7B-Instruct, GPT4o.

#### 3. Configure a video benchmark

```bash
# List available dataset configurations
python scripts/list_benchmarks.py --datasets
```

Each configuration name encodes the benchmark + frame settings:
- `MVBench_8frame` — MVBench with 8 uniformly sampled frames
- `Video-MME_1fps_subs` — Video-MME at 1fps with subtitles
- `MMBench_Video_8frame_pack` — MMBench-Video with questions packed per video

#### 4. Run inference

```bash
python scripts/run_evaluation.py \
    --model Video-LLaVA-7B \
    --dataset MVBench_8frame \
    --mode infer \
    --work-dir outputs/mvbench_run1
```

For distributed inference across multiple GPUs:
```bash
torchrun --nproc-per-node=4 scripts/run_evaluation.py \
    --model Video-LLaVA-7B \
    --dataset MVBench_8frame
```

#### 5. Run evaluation

```bash
python scripts/run_evaluation.py \
    --model Video-LLaVA-7B \
    --dataset MVBench_8frame \
    --mode eval \
    --work-dir outputs/mvbench_run1
```

#### 6. Summarize results

```bash
# Auto-discover and summarize all results in a directory
python scripts/summarize_results.py --work-dir outputs

# Compare specific models across benchmarks
python scripts/summarize_results.py \
    --models Video-LLaVA-7B PLLaVA-7B \
    --datasets MVBench Video-MME \
    --output comparison.csv
```

### Advanced Options

| Flag | Description |
|------|-------------|
| `--use-vllm` | Enable vLLM backend for faster inference on supported models |
| `--reuse` | Skip inference if prediction file already exists |
| `--verbose` | Enable debug-level logging |
| `--nframe N` | Override the dataset's default frame count |
| `--fps F` | Override the dataset's default fps |

### Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | Required for judge-based evaluation (e.g., MMBench-Video) |
| `LMUData` | Root directory for video dataset storage (default: `~/LMUData`) |
| `VLMEVALKIT_USE_MODELSCOPE` | Set to `1` to download datasets from ModelScope instead of HuggingFace |

---

## Supported Benchmarks

| Benchmark | Type | What It Measures |
|-----------|------|------------------|
| **MVBench** | Video MCQ | 18 categories of video understanding (action, temporal, spatial) |
| **Video-MME** | Video MCQ | Duration-based and domain-based video comprehension |
| **MMBench-Video** | Multi-dimensional | GPT-4-turbo judged scoring across multiple dimensions |
| **LongVideoBench** | Long video MCQ | Understanding of extended video content |
| **MLVU** | Long video | Long video understanding with varied question types |
| **TempCompass** | Temporal | Temporal reasoning and ordering in videos |

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints on all function signatures. Format with:

```bash
# Optional: format with ruff
ruff format src/ scripts/ tests/
ruff check src/ scripts/ tests/
```

---

## References

- [VLMEvalKit Repository](https://github.com/open-compass/VLMEvalKit) — Source evaluation toolkit
- [VLMEvalKit Quickstart](https://github.com/open-compass/VLMEvalKit/blob/main/docs/en/Quickstart.md) — Setup guide
- [VLMEvalKit Config System](https://github.com/open-compass/VLMEvalKit/blob/main/docs/en/ConfigSystem.md) — Configuration documentation
- [MVBench Paper](https://arxiv.org/abs/2311.17005) — MVBench benchmark
- [Video-MME Paper](https://arxiv.org/abs/2405.21075) — Video-MME benchmark

---

## License

This workflow is provided under the [Apache 2.0 License](https://www.apache.org/licenses/LICENSE-2.0), consistent with VLMEvalKit's license.
