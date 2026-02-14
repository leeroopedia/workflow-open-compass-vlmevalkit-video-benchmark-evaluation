"""Tests for configuration loading and dataset/model registries."""

import os
import tempfile
from pathlib import Path

import pytest
import yaml

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config, get_config_value, _apply_overrides
from src.data.dataset_config import (
    SUPPORTED_VIDEO_DATASETS,
    list_video_datasets,
    get_dataset_config,
)
from src.models.registry import (
    VIDEO_MODELS,
    list_video_models,
    get_model_info,
    validate_model,
)


class TestConfigLoading:
    """Tests for YAML config loading."""

    def test_load_valid_config(self, tmp_path):
        config_data = {"model": {"name": "Test"}, "dataset": {"name": "MVBench"}}
        config_file = tmp_path / "test.yaml"
        config_file.write_text(yaml.dump(config_data))

        result = load_config(str(config_file))
        assert result["model"]["name"] == "Test"

    def test_load_missing_config(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/config.yaml")

    def test_apply_overrides(self):
        config = {"model": {"name": "old"}, "inference": {"api_nproc": 4}}
        overrides = {"model.name": "new", "inference.api_nproc": 8}
        result = _apply_overrides(config, overrides)
        assert result["model"]["name"] == "new"
        assert result["inference"]["api_nproc"] == 8

    def test_get_config_value(self):
        config = {"a": {"b": {"c": 42}}}
        assert get_config_value(config, "a.b.c") == 42
        assert get_config_value(config, "a.b.d", "default") == "default"
        assert get_config_value(config, "x.y.z") is None


class TestDatasetConfig:
    """Tests for the video dataset configuration registry."""

    def test_registry_not_empty(self):
        assert len(SUPPORTED_VIDEO_DATASETS) > 0

    def test_mvbench_configs_exist(self):
        assert "MVBench_8frame" in SUPPORTED_VIDEO_DATASETS
        assert "MVBench_64frame" in SUPPORTED_VIDEO_DATASETS

    def test_video_mme_configs_exist(self):
        assert "Video-MME_8frame" in SUPPORTED_VIDEO_DATASETS
        assert "Video-MME_1fps" in SUPPORTED_VIDEO_DATASETS
        assert "Video-MME_1fps_subs" in SUPPORTED_VIDEO_DATASETS

    def test_frame_config_exclusive(self):
        """Each config should have either nframe or fps set, not both."""
        for name, cfg in SUPPORTED_VIDEO_DATASETS.items():
            has_nframe = cfg.nframe > 0
            has_fps = cfg.fps > 0
            assert has_nframe != has_fps, (
                f"{name}: must have exactly one of nframe or fps"
            )

    def test_list_video_datasets_returns_sorted(self):
        result = list_video_datasets()
        assert result == sorted(result)

    def test_get_dataset_config_found(self):
        cfg = get_dataset_config("MVBench_8frame")
        assert cfg is not None
        assert cfg.nframe == 8
        assert cfg.dataset_class == "MVBench"

    def test_get_dataset_config_not_found(self):
        cfg = get_dataset_config("NonExistentDataset")
        assert cfg is None

    def test_subtitle_config(self):
        cfg = get_dataset_config("Video-MME_1fps_subs")
        assert cfg is not None
        assert cfg.use_subtitle is True


class TestModelRegistry:
    """Tests for the video model registry."""

    def test_registry_not_empty(self):
        assert len(VIDEO_MODELS) > 0

    def test_video_llava_exists(self):
        assert "Video-LLaVA-7B" in VIDEO_MODELS
        info = VIDEO_MODELS["Video-LLaVA-7B"]
        assert info.video_llm is True
        assert info.model_path != ""

    def test_list_video_models_returns_sorted(self):
        result = list_video_models()
        assert result == sorted(result)

    def test_get_model_info(self):
        info = get_model_info("Video-LLaVA-7B")
        assert info is not None
        assert info.name == "Video-LLaVA-7B"

    def test_get_model_info_not_found(self):
        info = get_model_info("NonExistentModel")
        assert info is None

    def test_validate_known_model(self):
        assert validate_model("Video-LLaVA-7B") is True

    def test_validate_unknown_model(self):
        assert validate_model("CompletelyFakeModel") is False
