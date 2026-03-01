"""
Symplectic leapfrog integrator for N-body.

Physical assumptions (physics_constraints.mdc):
- Leapfrog integrator required; energy drift < 1% over simulation.
- Time step dt in Gyr; positions in kpc, velocities in kpc/Gyr, masses in M_sun.
"""

from __future__ import annotations

import numpy as np
from . import constants
from .gravity import compute_accelerations_vectorized


def leapfrog_step(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    dt: float,
    softening: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """
    One symplectic kick-drift-kick step.

    positions, velocities: (n, 3) in kpc and kpc/Gyr
    masses: (n,) M_sun
    dt: time step in Gyr

    Returns: (positions_new, velocities_new) same shapes and units.
    """
    acc = compute_accelerations_vectorized(positions, masses, softening=softening)
    v_half = velocities + 0.5 * dt * acc
    positions_new = positions + dt * v_half
    acc_new = compute_accelerations_vectorized(positions_new, masses, softening=softening)
    velocities_new = v_half + 0.5 * dt * acc_new
    return positions_new, velocities_new


def total_energy(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    softening: float = 1e-6,
) -> float:
    """
    Total energy E = T + U in M_sun * (kpc/Gyr)^2.
    T = 0.5 * sum_i m_i v_i^2, U = -G * sum_{i<j} m_i*m_j/r_ij.
    """
    T = 0.5 * np.sum(masses * np.sum(velocities ** 2, axis=1))
    n = positions.shape[0]
    U = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            r = max(np.linalg.norm(positions[i] - positions[j]), softening)
            U -= masses[i] * masses[j] / r
    U = U * constants.G_KPC_GYR_MSUN
    return T + U


def run_simulation(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    dt: float,
    n_steps: int,
    softening: float = 1e-6,
    log_energy_every: int | None = None,
) -> tuple[np.ndarray, np.ndarray, list[float] | None]:
    """
    Evolve system with leapfrog for n_steps.

    Returns: (positions_final, velocities_final, energy_history or None).
    If log_energy_every is set, energy_history is list of total energy every log_energy_every steps.
    """
    pos = np.array(positions, copy=True)
    vel = np.array(velocities, copy=True)
    energy_history = [] if log_energy_every else None
    for step in range(n_steps):
        if log_energy_every and step % log_energy_every == 0:
            e = total_energy(pos, vel, masses, softening)
            if energy_history is not None:
                energy_history.append(e)
        pos, vel = leapfrog_step(pos, vel, masses, dt, softening)
    if log_energy_every is not None and energy_history is not None:
        e = total_energy(pos, vel, masses, softening)
        energy_history.append(e)
    return pos, vel, energy_history
