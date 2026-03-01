# Cursor Rules — Dark Matter Subhalo Detection

## 1. Scientific Rigor
- All simulations must log:
  - Random seed
  - Physical constants used
  - Units
- No dimensionless values without explicit documentation.

## 2. Reproducibility
- Deterministic simulation mode required.
- All configs must be version-controlled.
- Save full model + optimizer state.

## 3. Physics Integrity
- No non-physical forces.
- Time integration must conserve energy within tolerance.
- Unit tests required for gravitational solver.

## 4. ML Discipline
- No real Gaia data used during simulation-only training.
- Simulated labels must never leak into evaluation on real data.
- Validation required before inference.

## 5. Performance
- Vectorized N-body operations.
- Optional GPU acceleration (CUDA).
- Mixed precision allowed for ML only.

## 6. Statistical Claims
- No dark matter claims without:
  - Monte Carlo significance test
  - Comparison to null hypothesis
  - Uncertainty quantification

## 7. Documentation
Each module must define:
- Physical assumptions
- Input/output shape
- Units of measurement