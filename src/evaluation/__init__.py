"""Evaluation and results analysis for video benchmarks."""

from src.evaluation.evaluator import run_evaluation
from src.evaluation.summarize import summarize_results, get_score

__all__ = ["run_evaluation", "summarize_results", "get_score"]
