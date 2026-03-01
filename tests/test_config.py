"""Unit tests: config loading and validation."""
import tempfile
from pathlib import Path
import yaml
import pytest
from src.data.config import load_config, ExperimentConfig, REQUIRED_KEYS


def test_load_config():
    cfg = load_config("configs/base_config.yaml")
    assert cfg.experiment_name == "subhalo_detector_v1"
    assert cfg.seed == 42
    assert cfg.n_particles == 200000
    assert "experiment" in cfg.raw


def test_config_missing_keys():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump({"experiment": {"name": "x"}}, f)
        path = f.name
    try:
        with pytest.raises(ValueError, match="missing required"):
            load_config(path)
    finally:
        Path(path).unlink(missing_ok=True)


def test_config_hash():
    cfg = load_config("configs/base_config.yaml")
    h = cfg.config_hash()
    assert isinstance(h, str)
    assert len(h) == 12
