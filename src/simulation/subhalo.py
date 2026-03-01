"""
Subhalo injection for N-body simulations.

Physical assumptions (physics_constraints.mdc):
- Mass range 10^6 to 10^9 solar masses.
- Spatial distribution follows host halo density profile.
- Velocity distribution from halo dispersion model.
"""

from __future__ import annotations

import numpy as np
from .nfw import NFWHalo
from . import constants


def inject_subhalos(
    halo: NFWHalo,
    n_subhalos: int,
    mass_min: float,
    mass_max: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate subhalo particles: positions (kpc), velocities (kpc/Gyr), masses (M_sun).

    Positions and velocities sampled from host NFW (same as stellar tracers).
    Masses log-uniform in [mass_min, mass_max] (solar masses).
    """
    positions = halo.sample_positions(n_subhalos, rng)
    velocities = halo.sample_velocities_at_positions(positions, rng)
    log_m_min = np.log10(mass_min)
    log_m_max = np.log10(mass_max)
    masses = 10.0 ** rng.uniform(log_m_min, log_m_max, size=n_subhalos)
    return positions, velocities, masses


def create_clean_and_perturbed_runs(
    halo: NFWHalo,
    n_particles: int,
    n_subhalos: int,
    mass_min: float,
    mass_max: float,
    rng: np.random.Generator,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
]:
    """
    Create initial conditions for (1) clean halo and (2) halo + subhalos.

    Returns:
      clean: (pos_star, vel_star, mass_star) — stellar tracers only, same for both.
      perturbed: (pos_all, vel_all, mass_all, n_star, n_sub) — tracers first, then subhalos.
    """
    pos_star = halo.sample_positions(n_particles, rng)
    vel_star = halo.sample_velocities_at_positions(pos_star, rng)
    # Stellar tracers: equal mass for simplicity (e.g. 1 M_sun each or total mass / n)
    mass_star = np.full(n_particles, halo.virial_mass / n_particles, dtype=float)

    pos_sub, vel_sub, mass_sub = inject_subhalos(halo, n_subhalos, mass_min, mass_max, rng)

    pos_all = np.vstack([pos_star, pos_sub])
    vel_all = np.vstack([vel_star, vel_sub])
    mass_all = np.concatenate([mass_star, mass_sub])

    clean = (pos_star, vel_star, mass_star)
    perturbed = (pos_all, vel_all, mass_all, n_particles, n_subhalos)
    return clean, perturbed
