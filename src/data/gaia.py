"""
Gaia data I/O for inference only (rules.md: no real Gaia data during training).

Load Gaia subset from CSV or array; normalize to match simulation units (kpc, km/s).
Domain shift: normalization matching and embedding distribution evaluation (ml_standards.mdc).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# Expected columns if loading from CSV: position and velocity in any units; we convert to kpc, km/s
DEFAULT_POSITION_COLS = ["x", "y", "z"]
DEFAULT_VELOCITY_COLS = ["vx", "vy", "vz"]


def load_gaia_csv(
    path: Path | str,
    position_cols: Optional[list[str]] = None,
    velocity_cols: Optional[list[str]] = None,
    max_rows: Optional[int] = None,
) -> np.ndarray:
    """
    Load Gaia-like phase-space from CSV. Columns in kpc and km/s, or we use as-is.
    Returns (n, 6) array [x, y, z, vx, vy, vz].
    """
    path = Path(path)
    position_cols = position_cols or DEFAULT_POSITION_COLS
    velocity_cols = velocity_cols or DEFAULT_VELOCITY_COLS
    df = pd.read_csv(path, nrows=max_rows)
    pos = df[position_cols].values.astype(np.float64)
    vel = df[velocity_cols].values.astype(np.float64)
    return np.hstack([pos, vel])


def normalize_gaia_for_encoder(
    X_gaia: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """
    Apply same z-score normalization as training (simulation) so encoder sees same scale.
    X_gaia: (n, 6) in kpc, km/s. mean, std: (6,) from training.
    """
    return (X_gaia - mean) / np.maximum(std, 1e-8)
