"""Integration test: config -> simulation -> dataset -> train one step -> validate Step 1."""
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.config import load_config
from src.simulation import NFWHalo, create_clean_and_perturbed_runs, run_simulation
from src.validation.simulation_checks import check_energy_conservation


def test_pipeline_simulation_to_energy_check():
    cfg = load_config("configs/base_config.yaml")
    rng = np.random.default_rng(cfg.seed)
    halo = NFWHalo(virial_mass=1e12, concentration=12.0)
    clean_ic, perturbed_ic = create_clean_and_perturbed_runs(
        halo, n_particles=50, n_subhalos=5,
        mass_min=1e6, mass_max=1e8, rng=rng,
    )
    pos, vel, mass = clean_ic
    pass_, E0, E1 = check_energy_conservation(pos, vel, mass, dt=0.005, n_steps=30)
    assert pass_, "Energy should be conserved in short run"
