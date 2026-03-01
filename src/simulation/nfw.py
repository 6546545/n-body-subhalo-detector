"""
Navarro-Frenk-White (NFW) dark matter halo model.

Physical assumptions (physics_constraints.mdc):
- Default profile: NFW.
- Parameters: virial mass (M_sun), scale radius (kpc), concentration (dimensionless).

Input/output: all positions in kpc, velocities in kpc/Gyr (internal) or km/s (documented),
masses in M_sun. Density in M_sun/kpc^3.
"""

from __future__ import annotations

import numpy as np
from . import constants

# Critical density ~140 M_sun/kpc^3 for H0 ~ 70 km/s/Mpc (delta_vir=200)
RHO_CRIT_MSUN_KPC3 = 140.0
DELTA_VIR = 200.0


class NFWHalo:
    """
    NFW halo: rho(r) = rho_s / ((r/r_s)*(1+r/r_s)^2).
    Units: r in kpc, masses in M_sun, G from constants.G_KPC_GYR_MSUN.
    """

    def __init__(
        self,
        virial_mass: float,
        concentration: float,
        rho_crit: float = RHO_CRIT_MSUN_KPC3,
        delta_vir: float = DELTA_VIR,
    ):
        """
        virial_mass: M_vir in M_sun.
        concentration: c = r_vir / r_s (dimensionless).
        rho_crit: critical density in M_sun/kpc^3 (for r_vir definition).
        delta_vir: overdensity (e.g. 200).
        """
        self.virial_mass = float(virial_mass)
        self.concentration = float(concentration)
        self.rho_crit = float(rho_crit)
        self.delta_vir = float(delta_vir)
        # r_vir from M_vir = (4/3)*pi*r_vir^3 * delta_vir * rho_crit
        self.r_vir = (self.virial_mass / (self.delta_vir * (4.0 / 3.0) * np.pi * self.rho_crit)) ** (1.0 / 3.0)
        self.r_s = self.r_vir / self.concentration
        # M(<r) = 4*pi*rho_s*r_s^3 * (ln(1+x) - x/(1+x)); at r_vir, x=c, M=M_vir
        # so rho_s = M_vir / (4*pi*r_s^3 * (ln(1+c) - c/(1+c)))
        c = self.concentration
        self._f_c = np.log(1.0 + c) - c / (1.0 + c)
        self.rho_s = self.virial_mass / (4.0 * np.pi * self.r_s**3 * self._f_c)

    def density(self, r: np.ndarray) -> np.ndarray:
        """Density in M_sun/kpc^3. r in kpc (scalar or array)."""
        r = np.asarray(r, dtype=float)
        x = np.maximum(r / self.r_s, 1e-10)
        return self.rho_s / (x * (1.0 + x) ** 2)

    def mass_enclosed(self, r: np.ndarray) -> np.ndarray:
        """Mass enclosed within r in M_sun. r in kpc."""
        r = np.asarray(r, dtype=float)
        x = np.maximum(r / self.r_s, 1e-10)
        return 4.0 * np.pi * self.rho_s * self.r_s**3 * (np.log(1.0 + x) - x / (1.0 + x))

    def potential(self, r: np.ndarray) -> np.ndarray:
        """Gravitational potential Phi(r) in (kpc/Gyr)^2. r in kpc."""
        r = np.asarray(r, dtype=float)
        x = np.maximum(r / self.r_s, 1e-10)
        # Phi = -4*pi*G*rho_s*r_s^2 * ln(1+x)/x
        return -constants.G_KPC_GYR_MSUN * 4.0 * np.pi * self.rho_s * self.r_s**2 * np.log(1.0 + x) / x

    def circular_velocity(self, r: np.ndarray) -> np.ndarray:
        """Circular velocity v_c in kpc/Gyr. r in kpc."""
        M = self.mass_enclosed(r)
        r = np.asarray(r, dtype=float)
        r = np.maximum(r, 1e-10)
        return np.sqrt(constants.G_KPC_GYR_MSUN * M / r)

    def velocity_dispersion_isotropic(self, r: np.ndarray) -> np.ndarray:
        """Approximate isotropic velocity dispersion in kpc/Gyr (for sampling)."""
        vc = self.circular_velocity(r)
        return vc / np.sqrt(3.0)

    def sample_positions(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Sample n positions (r in kpc) from NFW density. Returns (n,3) in Cartesian."""
        # Sample r from rho(r)*4*pi*r^2. Use rejection: max at r~r_s.
        r_max = self.r_vir
        rho_max = self.rho_s * 4.0 / 27.0  # max of rho*r^2 at r=2*r_s
        n_try = 0
        r_samples = []
        while len(r_samples) < n:
            n_try += 4 * n
            u = rng.uniform(0, r_max ** 3, size=4 * n) ** (1.0 / 3.0)
            rho_u = self.density(u)
            p = rho_u * u * u
            accept = rng.uniform(size=4 * n) < p / (rho_max * r_max * r_max)
            r_samples.extend(u[accept].tolist())
        r = np.array(r_samples[:n], dtype=float)
        # Isotropic directions
        phi = rng.uniform(0, 2 * np.pi, size=n)
        theta = np.arccos(rng.uniform(-1, 1, size=n))
        x = r * np.sin(theta) * np.cos(phi)
        y = r * np.sin(theta) * np.sin(phi)
        z = r * np.cos(theta)
        return np.column_stack([x, y, z])

    def sample_velocities_at_positions(
        self, positions: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """
        Sample isotropic velocities (in kpc/Gyr) at given positions.
        Dispersion from local circular velocity / sqrt(3).
        Returns (n,3) in kpc/Gyr.
        """
        r = np.linalg.norm(positions, axis=1)
        r = np.maximum(r, 0.01 * self.r_s)
        sigma = self.velocity_dispersion_isotropic(r)
        # Isotropic Gaussian
        v = rng.standard_normal((len(r), 3))
        v = v * sigma[:, np.newaxis]
        return v.astype(float)
