#!/usr/bin/env python3
"""
Gaia inference (validation_protocol.mdc Step 4): apply detector to Gaia subset,
produce anomaly density map on sky, run Monte Carlo shuffle test.
Step 5: p-value, bootstrap CI (significance.py).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.config import load_config
from src.data.gaia import load_gaia_csv, normalize_gaia_for_encoder
from src.validation.ml_validation import load_detector
from src.validation.significance import monte_carlo_shuffle_test, bootstrap_ci


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--checkpoint-dir", default="output/checkpoints")
    parser.add_argument("--gaia-csv", default=None, help="Path to Gaia-like CSV (x,y,z,vx,vy,vz)")
    parser.add_argument("--sky-cols", nargs=2, default=["l", "b"], help="Sky coordinate column names")
    parser.add_argument("--output", default="output/gaia_anomalies.npz")
    parser.add_argument("--n-permutations", type=int, default=500)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = load_detector(
        args.checkpoint_dir,
        device,
        embedding_dim=cfg.embedding_dim,
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.layers,
    )
    norm = np.load(Path(args.checkpoint_dir) / "normalization.npz")
    mean, std = norm["mean"], norm["std"]

    if args.gaia_csv and Path(args.gaia_csv).exists():
        X_gaia = load_gaia_csv(args.gaia_csv, max_rows=10000)
    else:
        # Synthetic Gaia-like data for testing: sample from normal
        np.random.seed(cfg.seed)
        X_gaia = np.random.randn(1000, 6).astype(np.float32) * 10

    X_norm = normalize_gaia_for_encoder(X_gaia, mean, std)
    X_t = torch.as_tensor(X_norm, dtype=torch.float32, device=device)
    with torch.no_grad():
        anomaly_scores = model.anomaly_score(X_t).cpu().numpy()

    # Sky map: if we had (l, b) we would bin; here use first two coords as proxy
    sky_coords = X_gaia[:, :2]
    anomaly_density_map = np.histogram2d(
        sky_coords[:, 0], sky_coords[:, 1],
        bins=20,
        weights=anomaly_scores,
    )[0]

    np.savez(
        args.output,
        anomaly_scores=anomaly_scores,
        sky_coords=sky_coords,
        anomaly_density_map=anomaly_density_map,
    )
    print(f"Saved {args.output}")

    # Shuffle test: compare anomaly sum in two random halves
    n = len(anomaly_scores)
    half = n // 2
    stat_obs = np.sum(anomaly_scores[:half]) - np.sum(anomaly_scores[half:])
    def stat_fn(a, b):
        return np.sum(a) - np.sum(b)
    p_value = monte_carlo_shuffle_test(
        stat_obs,
        anomaly_scores[:half],
        anomaly_scores[half:],
        stat_fn,
        n_permutations=args.n_permutations,
        seed=cfg.seed,
    )
    point, lo, hi = bootstrap_ci(anomaly_scores, np.mean, n_bootstrap=500, seed=cfg.seed)
    print(f"Shuffle test p-value: {p_value:.4f}")
    print(f"Anomaly score mean: {point:.4f} [{lo:.4f}, {hi:.4f}] (95% CI)")
    print("Done.")


if __name__ == "__main__":
    main()
