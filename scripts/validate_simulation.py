#!/usr/bin/env python3
"""Run validation protocol Step 1: simulation validation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.simulation import NFWHalo
from src.validation.simulation_checks import run_step1_validation


def main():
    halo = NFWHalo(virial_mass=1e12, concentration=12.0)
    result = run_step1_validation(
        halo,
        n_particles=300,
        n_subhalos=10,
        mass_min=1e6,
        mass_max=1e8,
        dt=0.005,
        energy_steps=80,
        profile_steps=30,
        seed=42,
    )
    print("Step 1 Validation results:")
    for k, v in result.items():
        print(f"  {k}: {v}")
    all_pass = result["energy_pass"] and result["profile_pass"] and result["survival_pass"]
    print(f"\nStep 1 PASS: {all_pass}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
