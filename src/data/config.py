"""
Config loader for N-body Subhalo Detector.

Loads YAML config; validates required keys (experiment, simulation, model, training, inference).
All dimensionless values (e.g. seed, layers) are documented in this module and in base_config.yaml.
Units for physical quantities are defined in simulation.constants.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml


REQUIRED_KEYS = ("experiment", "simulation", "model", "training", "inference")


class ExperimentConfig:
    """Typed view of experiment config. Raw YAML also available via .raw."""

    def __init__(self, raw: dict[str, Any], path: Path | None = None):
        self.raw = raw
        self.path = path
        self._experiment = raw.get("experiment", {})
        self._simulation = raw.get("simulation", {})
        self._model = raw.get("model", {})
        self._training = raw.get("training", {})
        self._inference = raw.get("inference", {})

    @property
    def experiment_name(self) -> str:
        return self._experiment.get("name", "unnamed")

    @property
    def seed(self) -> int:
        """Random seed (dimensionless); used for reproducibility."""
        return int(self._experiment.get("seed", 42))

    @property
    def device(self) -> str:
        return str(self._experiment.get("device", "cpu"))

    @property
    def n_particles(self) -> int:
        return int(self._simulation.get("n_particles", 200_000))

    @property
    def halo_mass(self) -> float:
        """Halo virial mass in solar masses."""
        return float(self._simulation.get("halo_mass", 1e12))

    @property
    def subhalo_count(self) -> int:
        return int(self._simulation.get("subhalo_count", 50))

    @property
    def subhalo_mass_min(self) -> float:
        """Min subhalo mass in solar masses."""
        return float(self._simulation.get("subhalo_mass_min", 1e6))

    @property
    def subhalo_mass_max(self) -> float:
        """Max subhalo mass in solar masses."""
        return float(self._simulation.get("subhalo_mass_max", 1e9))

    @property
    def time_steps(self) -> int:
        return int(self._simulation.get("time_steps", 500))

    @property
    def dt(self) -> float:
        """Time step in Gyr."""
        return float(self._simulation.get("dt", 0.01))

    @property
    def embedding_dim(self) -> int:
        return int(self._model.get("embedding_dim", 256))

    @property
    def hidden_dim(self) -> int:
        return int(self._model.get("hidden_dim", 512))

    @property
    def layers(self) -> int:
        return int(self._model.get("layers", 6))

    @property
    def batch_size(self) -> int:
        return int(self._training.get("batch_size", 1024))

    @property
    def epochs(self) -> int:
        return int(self._training.get("epochs", 100))

    @property
    def learning_rate(self) -> float:
        return float(self._training.get("learning_rate", 1e-4))

    @property
    def weight_decay(self) -> float:
        return float(self._training.get("weight_decay", 1e-5))

    @property
    def anomaly_threshold(self) -> float:
        """Anomaly score threshold (dimensionless, in [0,1])."""
        return float(self._inference.get("anomaly_threshold", 0.95))

    def config_hash(self) -> str:
        """Hash of raw config for reproducibility (e.g. checkpoint naming)."""
        blob = yaml.dump(self.raw, sort_keys=True, default_flow_style=False)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate YAML config. Raises ValueError if required keys missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    with open(path) as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError("Config must be a YAML mapping.")

    missing = [k for k in REQUIRED_KEYS if k not in raw]
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")

    return ExperimentConfig(raw, path=path)
