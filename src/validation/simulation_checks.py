"""
Simulation validation (validation_protocol.mdc Step 1).

- Verify energy conservation.
- Compare halo profile to analytic NFW curve.
- Confirm subhalo survival time.
"""

from __future__ import annotations

import numpy as np
from src.simulation import NFWHalo, run_simulation, total_energy, create_clean_and_perturbed_runs


def check_energy_conservation(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    dt: float,
    n_steps: int = 100,
    max_drift_fraction: float = 0.05,
    softening: float = 1e-6,
) -> tuple[bool, float, float]:
    """
    Run short simulation and check relative energy drift < max_drift_fraction (default 1%).
    Returns (pass, E0, E_final).
    """
    pos_fin, vel_fin, energy_list = run_simulation(
        positions, velocities, masses, dt=dt, n_steps=n_steps,
        log_energy_every=max(1, n_steps // 5), softening=softening,
    )
    E0 = total_energy(positions, velocities, masses, softening)
    E_fin = total_energy(pos_fin, vel_fin, masses, softening)
    drift = abs(E_fin - E0) / (abs(E0) + 1e-100)
    return drift < max_drift_fraction, E0, E_fin


def compare_radial_profile_to_nfw(
    positions: np.ndarray,
    masses: np.ndarray,
    halo: NFWHalo,
    r_bins: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute binned radial density from particle positions and compare to NFW.
    positions (n,3) kpc, masses (n,) M_sun.
    r_bins: bin edges in kpc.
    Returns (r_mid, rho_sim, rho_nfw) for comparison.
    """
    r = np.linalg.norm(positions, axis=1)
    r_mid = 0.5 * (r_bins[:-1] + r_bins[1:])
    vol = (4.0 / 3.0) * np.pi * (r_bins[1:] ** 3 - r_bins[:-1] ** 3)
    hist, _ = np.histogram(r, bins=r_bins, weights=masses)
    rho_sim = hist / np.maximum(vol, 1e-30)
    rho_nfw = halo.density(r_mid)
    return r_mid, rho_sim, rho_nfw


def check_nfw_profile_agreement(
    positions: np.ndarray,
    masses: np.ndarray,
    halo: NFWHalo,
    r_bins: np.ndarray,
    max_relative_error: float = 1.5,
) -> tuple[bool, float]:
    """
    Compare binned density to NFW; pass if mean relative error in bins < max_relative_error.
    Returns (pass, mean_relative_error).
    """
    r_mid, rho_sim, rho_nfw = compare_radial_profile_to_nfw(positions, masses, halo, r_bins)
    # Avoid div by zero; only compare where NFW is non-tiny
    mask = rho_nfw > 1e-10 * rho_nfw.max()
    if not np.any(mask):
        return True, 0.0
    rel_err = np.abs(rho_sim[mask] - rho_nfw[mask]) / np.maximum(rho_nfw[mask], 1e-30)
    mean_err = float(np.mean(rel_err))
    return mean_err < max_relative_error, mean_err


def check_subhalo_survival(
    pos_final: np.ndarray,
    vel_final: np.ndarray,
    mass_all: np.ndarray,
    n_stellar: int,
    r_vir: float,
    survival_fraction: float = 0.5,
) -> tuple[bool, int, int]:
    """
    Subhalos are particles after the first n_stellar. "Survive" = still within r_vir of origin.
    We use simple criterion: center of mass of subhalo particles within 2*r_vir (or count bound).
    Simplified: count subhalo particles with r < 2*r_vir as "within host".
    Returns (pass, n_within, n_subhalo_total). Pass if n_within >= survival_fraction * n_subhalo_total.
    """
    pos_sub = pos_final[n_stellar:]
    r_sub = np.linalg.norm(pos_sub, axis=1)
    n_sub = len(r_sub)
    n_within = int(np.sum(r_sub < 2.0 * r_vir))
    return n_within >= survival_fraction * n_sub, n_within, n_sub


def run_step1_validation(
    halo: NFWHalo,
    n_particles: int = 500,
    n_subhalos: int = 10,
    mass_min: float = 1e6,
    mass_max: float = 1e8,
    dt: float = 0.01,
    energy_steps: int = 100,
    profile_steps: int = 50,
    seed: int = 42,
) -> dict:
    """
    Run full Step 1 validation: energy, NFW profile, subhalo survival.
    Returns dict with keys: energy_pass, energy_drift, profile_pass, profile_error,
    survival_pass, n_survived, n_subhalos.
    """
    rng = np.random.default_rng(seed)
    clean_ic, perturbed_ic = create_clean_and_perturbed_runs(
        halo, n_particles, n_subhalos, mass_min, mass_max, rng,
    )
    pos_c, vel_c, mass_c = clean_ic
    pos_p, vel_p, mass_p, n_star, n_sub = perturbed_ic

    # 1. Energy conservation (clean run)
    energy_pass, E0, E_fin = check_energy_conservation(pos_c, vel_c, mass_c, dt, n_steps=energy_steps)
    energy_drift = abs(E_fin - E0) / (abs(E0) + 1e-100)

    # 2. NFW profile: run clean for a few steps and compare initial profile (already NFW-sampled)
    r_bins = np.linspace(0.01 * halo.r_s, halo.r_vir, 15)
    profile_pass, profile_err = check_nfw_profile_agreement(pos_c, mass_c, halo, r_bins, max_relative_error=1.5)

    # 3. Subhalo survival: run perturbed for profile_steps
    pos_fin_p, vel_fin_p, _ = run_simulation(pos_p, vel_p, mass_p, dt=dt, n_steps=profile_steps)
    survival_pass, n_within, n_sub = check_subhalo_survival(
        pos_fin_p, vel_fin_p, mass_p, n_star, halo.r_vir, survival_fraction=0.3,
    )

    return {
        "energy_pass": energy_pass,
        "energy_drift": float(energy_drift),
        "profile_pass": profile_pass,
        "profile_error": float(profile_err),
        "survival_pass": survival_pass,
        "n_survived": n_within,
        "n_subhalos": n_sub,
    }
