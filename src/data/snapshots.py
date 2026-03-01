"""
Simulation snapshot I/O and phase-space extraction.

Output units for ML: positions in kpc, velocities in km/s (see physics_constraints.mdc).
"""

from __future__ import annotations

import json
import json
from pathlib import Path

import numpy as np

from src.simulation import constants


def extract_stellar_phase_space(
    positions: np.ndarray,
    velocities: np.ndarray,
    n_stellar: int,
    velocity_units_kpc_gyr: bool = True,
) -> np.ndarray:
    """
    Extract (x, y, z, vx, vy, vz) for stellar particles only.
    positions (n,3) kpc, velocities (n,3) kpc/Gyr or km/s.
    Returns (n_stellar, 6) in kpc, km/s.
    """
    pos = positions[:n_stellar]
    vel = velocities[:n_stellar]
    if velocity_units_kpc_gyr:
        vel_km_s = vel * constants.KPC_PER_GYR_TO_KM_PER_S
    else:
        vel_km_s = vel
    return np.hstack([pos, vel_km_s]).astype(np.float64)


def save_snapshot(
    path: Path | str,
    phase_space: np.ndarray,
    label: int,
    metadata: dict,
) -> None:
    """Save phase_space (n, 6), label (0 or 1), and metadata as .npz + .json."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), phase_space=phase_space, label=np.int32(label))
    with open(path.with_suffix(".json"), "w") as f:
        json.dump(metadata, f, indent=2)


def load_snapshot(path: Path | str) -> tuple[np.ndarray, int, dict]:
    """Load phase_space, label, metadata from .npz + .json."""
    path = Path(path)
    data = np.load(path.with_suffix(".npz"))
    phase_space = data["phase_space"]
    label = int(data["label"])
    with open(path.with_suffix(".json")) as f:
        metadata = json.load(f)
    return phase_space, label, metadata
