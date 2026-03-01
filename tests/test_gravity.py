"""
Unit tests for gravitational solver (rules.md: unit tests required for gravitational solver).
Check force symmetry and scaling vs analytical point-mass.
"""
import numpy as np
import pytest
from src.simulation.gravity import compute_accelerations, compute_accelerations_vectorized
from src.simulation import constants

# Two particles: force on 1 from 2 should be G*M2/r^2 toward 2, and symmetric
def test_force_symmetry_two_particles():
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)  # 1 kpc apart
    masses = np.array([1e10, 1e10], dtype=float)  # M_sun
    acc = compute_accelerations(pos, masses, softening=1e-6)
    # a_0 from particle 1: toward (1,0,0), magnitude G*M/1^2
    expected_mag = constants.G_KPC_GYR_MSUN * 1e10 / (1.0 ** 2)
    np.testing.assert_allclose(np.linalg.norm(acc[0]), expected_mag, rtol=1e-5)
    np.testing.assert_allclose(acc[0], [expected_mag, 0, 0], rtol=1e-5)
    np.testing.assert_allclose(acc[1], [-expected_mag, 0, 0], rtol=1e-5)


def test_force_symmetry_vectorized():
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)
    masses = np.array([1e10, 1e10], dtype=float)
    acc = compute_accelerations_vectorized(pos, masses, softening=1e-6)
    expected_mag = constants.G_KPC_GYR_MSUN * 1e10 / (1.0 ** 2)
    np.testing.assert_allclose(acc[0], [expected_mag, 0, 0], rtol=1e-5)
    np.testing.assert_allclose(acc[1], [-expected_mag, 0, 0], rtol=1e-5)


def test_scaling_with_mass():
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)
    masses = np.array([0.0, 1e10], dtype=float)  # only second has mass
    acc = compute_accelerations_vectorized(pos, masses, softening=1e-6)
    expected = constants.G_KPC_GYR_MSUN * 1e10 / 1.0 ** 2
    np.testing.assert_allclose(acc[0, 0], expected, rtol=1e-5)
    masses2 = np.array([0.0, 2e10], dtype=float)
    acc2 = compute_accelerations_vectorized(pos, masses2, softening=1e-6)
    np.testing.assert_allclose(acc2[0, 0], 2 * expected, rtol=1e-5)


def test_scaling_with_distance():
    # a proportional to 1/r^2
    pos1 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)
    pos2 = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=float)
    masses = np.array([0.0, 1e10], dtype=float)
    acc1 = compute_accelerations_vectorized(pos1, masses, softening=1e-6)
    acc2 = compute_accelerations_vectorized(pos2, masses, softening=1e-6)
    np.testing.assert_allclose(acc2[0, 0], acc1[0, 0] / 4.0, rtol=1e-5)
