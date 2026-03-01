"""Unit tests: leapfrog energy conservation (rules.md)."""
import numpy as np
import pytest
from src.simulation import leapfrog_step, run_simulation, total_energy

def test_leapfrog_energy_conservation_short():
    # Use a bound configuration: two particles in circular-ish orbit
    np.random.seed(42)
    n = 4
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    velocities = np.zeros((n, 3))
    velocities[1] = [0, 0.01, 0]
    velocities[2] = [-0.01, 0, 0]
    masses = np.ones(n) * 1e8
    dt = 0.0005
    softening = 0.01
    E0 = total_energy(positions, velocities, masses, softening)
    pos, vel = positions.copy(), velocities.copy()
    for _ in range(50):
        pos, vel = leapfrog_step(pos, vel, masses, dt, softening)
    E1 = total_energy(pos, vel, masses, softening)
    drift = abs(E1 - E0) / (abs(E0) + 1e-100)
    assert drift < 0.05, f"Energy drift {drift} should be < 5% for short run"
