"""
Gravitational N-body solver (Newtonian).

Physical assumptions (physics_constraints.mdc):
- Newtonian gravity; G from constants; no relativistic corrections.
- No non-physical forces.

Input: positions (n,3) kpc, masses (n,) M_sun.
Output: accelerations (n,3) in kpc/Gyr^2.
"""

from __future__ import annotations

import numpy as np
from . import constants


def compute_accelerations(
    positions: np.ndarray,
    masses: np.ndarray,
    softening: float = 1e-6,
) -> np.ndarray:
    """
    Direct N^2 summation: a_i = G * sum_{j!=i} M_j * (r_j - r_i) / |r_j - r_i|^3.

    positions: (n, 3) in kpc
    masses: (n,) in M_sun
    softening: minimum radius in kpc to avoid divergence (dimensionless length in kpc).

    Returns: (n, 3) acceleration in kpc/Gyr^2.
    """
    positions = np.asarray(positions, dtype=float)
    masses = np.asarray(masses, dtype=float)
    n = positions.shape[0]
    acc = np.zeros_like(positions)
    for i in range(n):
        dr = positions - positions[i]  # (n, 3)
        r = np.linalg.norm(dr, axis=1)
        r = np.maximum(r, softening)
        # exclude self
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        dr_m = dr[mask]
        r_m = r[mask]
        m_m = masses[mask]
        acc[i] = constants.G_KPC_GYR_MSUN * np.sum(m_m[:, np.newaxis] * dr_m / (r_m[:, np.newaxis] ** 3), axis=0)
    return acc


def compute_accelerations_vectorized(
    positions: np.ndarray,
    masses: np.ndarray,
    softening: float = 1e-6,
) -> np.ndarray:
    """
    Vectorized direct N^2. Same units and I/O as compute_accelerations.
    """
    positions = np.asarray(positions, dtype=float)
    masses = np.asarray(masses, dtype=float)
    # dr[i,j] = positions[j] - positions[i]  => (n,n,3)
    dr = positions[np.newaxis, :, :] - positions[:, np.newaxis, :]
    r = np.linalg.norm(dr, axis=2)
    r = np.maximum(r, softening)
    np.fill_diagonal(r, np.inf)  # no self-force
    # a_i = G * sum_j m_j * (r_j - r_i) / r_ij^3
    inv_r3 = 1.0 / (r ** 3)
    acc = constants.G_KPC_GYR_MSUN * (dr * inv_r3[:, :, np.newaxis] * masses[np.newaxis, :, np.newaxis]).sum(axis=1)
    return acc
