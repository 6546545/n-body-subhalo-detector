"""
Physical constants and units for N-body simulations.

Units (physics_constraints.mdc):
- Length: kpc
- Velocity: km/s
- Mass: solar masses (M_sun)
- Time: Gyr

All conversions are explicit. G is in (kpc^3 / (Gyr^2 * M_sun)) so that
F = G * M / r^2 gives acceleration in kpc/Gyr^2; then we convert to km/s per Gyr
for velocity updates.

Physical assumptions (physics_constraints.mdc):
- Newtonian gravity only; no relativistic corrections.
"""

from __future__ import annotations

# G in SI: 6.67430e-11 m^3 / (kg * s^2)
# 1 kpc = 3.08567758149172e19 m
# 1 Gyr = 3.15576e16 s
# 1 M_sun = 1.988409870698051e30 kg
#
# G in kpc^3 / (Gyr^2 * M_sun):
# G_SI * (M_sun_kg) / (kpc_m^3 / Gyr_s^2)
# = G_SI * 1.988409870698051e30 / ( (3.08567758149172e19)^3 / (3.15576e16)^2 )
# = 6.67430e-11 * 1.988409870698051e30 * (3.15576e16)^2 / (3.08567758149172e19)^3
# ≈ 4.30091e-6 kpc^3 / (Gyr^2 * M_sun)

G_KPC_GYR_MSUN: float = 4.30091e-6  # kpc^3 / (Gyr^2 * M_sun)

# Conversion: 1 kpc/Gyr to km/s
# 1 kpc = 3.08567758149172e16 km, 1 Gyr = 3.15576e16 s
# 1 kpc/Gyr = 3.08567758149172e16 / 3.15576e16 ≈ 0.97779222163157 km/s
KPC_PER_GYR_TO_KM_PER_S: float = 0.97779222163157

# Inverse: km/s to kpc/Gyr
KM_PER_S_TO_KPC_PER_GYR: float = 1.0 / KPC_PER_GYR_TO_KM_PER_S


def acceleration_units() -> str:
    """Return string description of acceleration units used in internal arrays."""
    return "kpc/Gyr^2 (internal); velocities in kpc/Gyr then converted to km/s for output"


def velocity_km_s_to_kpc_gyr(v_km_s: float) -> float:
    """Convert velocity from km/s to kpc/Gyr (internal integration units)."""
    return v_km_s * KM_PER_S_TO_KPC_PER_GYR


def velocity_kpc_gyr_to_km_s(v_kpc_gyr: float) -> float:
    """Convert velocity from kpc/Gyr to km/s (output units)."""
    return v_kpc_gyr * KPC_PER_GYR_TO_KM_PER_S
