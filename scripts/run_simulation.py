#!/usr/bin/env python3
"""
Run N-body simulation: generate Milky Way potential, simulate, inject subhalos (optional),
evolve with leapfrog, extract stellar phase-space snapshots.
Logs seed, physical constants, units (rules.md).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.data.config import load_config
from src.data.snapshots import extract_stellar_phase_space, save_snapshot
from src.simulation import (
    NFWHalo,
    run_simulation as run_sim,
    create_clean_and_perturbed_runs,
    constants,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="N-body subhalo simulation")
    parser.add_argument("--config", type=str, default="configs/base_config.yaml", help="Path to YAML config")
    parser.add_argument("--output-dir", type=str, default="output/snapshots", help="Directory for snapshot outputs")
    parser.add_argument("--n-particles", type=int, default=None, help="Override n_particles (for testing)")
    parser.add_argument("--time-steps", type=int, default=None, help="Override time_steps")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg.seed
    n_particles = args.n_particles if args.n_particles is not None else cfg.n_particles
    time_steps = args.time_steps if args.time_steps is not None else cfg.time_steps

    print(f"Experiment: {cfg.experiment_name}")
    print(f"Config hash: {cfg.config_hash()}")
    print(f"Seed: {seed} (deterministic)")
    print(f"Units: kpc, km/s, M_sun, Gyr (G = {constants.G_KPC_GYR_MSUN} kpc^3/(Gyr^2*M_sun))")

    rng = np.random.default_rng(seed)
    # NFW: virial mass, concentration (dimensionless, typical 10-15 for MW)
    halo = NFWHalo(virial_mass=cfg.halo_mass, concentration=12.0)
    clean_ic, perturbed_ic = create_clean_and_perturbed_runs(
        halo,
        n_particles=n_particles,
        n_subhalos=cfg.subhalo_count,
        mass_min=cfg.subhalo_mass_min,
        mass_max=cfg.subhalo_mass_max,
        rng=rng,
    )
    pos_c, vel_c, mass_c = clean_ic
    pos_p, vel_p, mass_p, n_star, n_sub = perturbed_ic

    out_dir = Path(args.output_dir)
    metadata_base = {
        "experiment": cfg.experiment_name,
        "seed": seed,
        "units": {"length": "kpc", "velocity": "km/s", "mass": "M_sun", "time": "Gyr"},
        "G_kpc_gyr_msun": constants.G_KPC_GYR_MSUN,
        "dt_gyr": cfg.dt,
        "time_steps": time_steps,
        "n_stellar": n_star,
    }

    # Run clean (label 0)
    print("Running clean halo simulation...")
    pos_fin_c, vel_fin_c, energy_c = run_sim(
        pos_c, vel_c, mass_c,
        dt=cfg.dt,
        n_steps=time_steps,
        log_energy_every=max(1, time_steps // 10) if time_steps <= 1000 else None,
    )
    phase_c = extract_stellar_phase_space(pos_fin_c, vel_fin_c, n_star, velocity_units_kpc_gyr=True)
    meta_c = {**metadata_base, "label": 0, "run_type": "clean"}
    if energy_c:
        meta_c["energy_initial"] = float(energy_c[0])
        meta_c["energy_final"] = float(energy_c[-1])
    save_snapshot(out_dir / "clean.npz", phase_c, 0, meta_c)
    print(f"  Saved clean snapshot: {out_dir / 'clean.npz'}")

    # Run perturbed (label 1)
    print("Running halo + subhalos simulation...")
    pos_fin_p, vel_fin_p, energy_p = run_sim(
        pos_p, vel_p, mass_p,
        dt=cfg.dt,
        n_steps=time_steps,
        log_energy_every=max(1, time_steps // 10) if time_steps <= 1000 else None,
    )
    phase_p = extract_stellar_phase_space(pos_fin_p, vel_fin_p, n_star, velocity_units_kpc_gyr=True)
    meta_p = {**metadata_base, "label": 1, "run_type": "perturbed", "n_subhalos": n_sub}
    if energy_p:
        meta_p["energy_initial"] = float(energy_p[0])
        meta_p["energy_final"] = float(energy_p[-1])
    save_snapshot(out_dir / "perturbed.npz", phase_p, 1, meta_p)
    print(f"  Saved perturbed snapshot: {out_dir / 'perturbed.npz'}")

    print("Done.")


if __name__ == "__main__":
    main()
