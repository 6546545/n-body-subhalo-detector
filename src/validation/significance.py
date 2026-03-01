"""
Statistical significance (validation_protocol.mdc Step 5, rules.md).

Claims require: p-value < 0.01, bootstrap confidence interval, comparison to null.
Monte Carlo shuffle test and bootstrap for key statistics.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def monte_carlo_shuffle_test(
    statistic_observed: float,
    sample_a: np.ndarray,
    sample_b: np.ndarray,
    statistic_fn: Callable[[np.ndarray, np.ndarray], float],
    n_permutations: int = 1000,
    seed: int | None = None,
) -> float:
    """
    Shuffle labels between sample_a and sample_b; compute statistic under null.
    Returns two-sided p-value: fraction of permuted statistics >= |observed|.
    """
    rng = np.random.default_rng(seed)
    n_a, n_b = len(sample_a), len(sample_b)
    pooled = np.concatenate([sample_a, sample_b])
    count = 0
    for _ in range(n_permutations):
        perm = rng.permutation(n_a + n_b)
        sa = pooled[perm[:n_a]]
        sb = pooled[perm[n_a:]]
        s = statistic_fn(sa, sb)
        if abs(s) >= abs(statistic_observed):
            count += 1
    return (count + 1) / (n_permutations + 1)


def bootstrap_ci(
    values: np.ndarray,
    statistic_fn: Callable[[np.ndarray], float],
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int | None = None,
) -> tuple[float, float, float]:
    """
    Bootstrap confidence interval for statistic_fn(values).
    Returns (point_estimate, lower, upper).
    """
    rng = np.random.default_rng(seed)
    n = len(values)
    point = statistic_fn(values)
    boot = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot.append(statistic_fn(values[idx]))
    boot = np.array(boot)
    alpha = 1 - ci_level
    lower = np.percentile(boot, 100 * alpha / 2)
    upper = np.percentile(boot, 100 * (1 - alpha / 2))
    return float(point), float(lower), float(upper)


def anomaly_clustering_statistic(anomaly_scores: np.ndarray, sky_coords: np.ndarray) -> float:
    """
    Simple clustering statistic: weighted mean anomaly in sky (e.g. sum of score per pixel).
    sky_coords: (n, 2) e.g. (l, b) or (ra, dec). Returns sum of scores (or could be spatial variance).
    """
    return float(np.sum(anomaly_scores))
