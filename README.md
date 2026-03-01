# N-body Subhalo Detector

Detect dark matter subhalo signatures in stellar phase-space data using ML models trained on N-body simulations.

## Goal

1. Simulate a Milky Way–like halo (NFW).
2. Inject dark matter subhalos.
3. Evolve the system with a symplectic (leapfrog) integrator.
4. Train an ML model to recognize subhalo-induced perturbations.
5. Apply the trained detector to Gaia data and evaluate statistical significance.

## Setup

```bash
pip install -r requirements.txt
```

Configs live in `configs/` (e.g. `configs/base_config.yaml`). All configs are version-controlled. Units: kpc, km/s, solar masses, Gyr (see `.cursor/physics_constraints.mdc`).

## Usage

- **Simulation** (generates clean and perturbed snapshots):
  ```bash
  python scripts/run_simulation.py --config configs/base_config.yaml --output-dir output/snapshots
  ```
  Use `--n-particles` and `--time-steps` for quicker test runs.

- **Training** (train/val/test split, early stopping, ROC-AUC logging; saves full model + optimizer state):
  ```bash
  python scripts/train.py --config configs/base_config.yaml --snapshots output/snapshots --checkpoint-dir output/checkpoints
  ```

- **Validation**
  - Simulation (Step 1): energy conservation, NFW profile, subhalo survival  
    `python scripts/validate_simulation.py`
  - ML (Steps 2–3): ROC-AUC > 0.8, null test  
    `python scripts/validate.py`

- **Gaia inference** (Step 4–5): apply detector, anomaly sky map, shuffle test, bootstrap CI  
  `python scripts/run_gaia_inference.py --checkpoint-dir output/checkpoints [--gaia-csv path/to/gaia.csv]`

## Validation protocol

See `.cursor/validation_protocol.mdc` for the full sequence (Steps 1–5). Scientific claims require p-value < 0.01, bootstrap confidence interval, and comparison to null (`.cursor/rules.md`).

## Project layout

- `src/simulation/` — N-body, NFW halo, gravity solver, leapfrog, subhalo injection
- `src/ml/` — phase-space encoder, subhalo detector, training, interpretability
- `src/validation/` — simulation checks, ML validation, null test, significance
- `src/data/` — config, snapshots, datasets, Gaia I/O (inference only)
- `configs/` — YAML configs
- `scripts/` — entry points
- `tests/` — unit and integration tests

## Reproducibility

- Deterministic mode: use the same `seed` in config.
- Checkpoints include config hash; scripts accept `--config`.
