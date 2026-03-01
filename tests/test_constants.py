"""Unit tests: constants and units (physics_constraints.mdc)."""
import numpy as np
from src.simulation import constants


def test_G_positive():
    assert constants.G_KPC_GYR_MSUN > 0


def test_velocity_conversion_roundtrip():
    v_km_s = 100.0
    v_kpc_gyr = constants.velocity_km_s_to_kpc_gyr(v_km_s)
    back = constants.velocity_kpc_gyr_to_km_s(v_kpc_gyr)
    np.testing.assert_allclose(back, v_km_s, rtol=1e-10)
