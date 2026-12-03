"""Nonparametric bootstrap CIs for differences in means (percentile method)."""

from __future__ import annotations

from typing import Any

import numpy as np


def bootstrap_means(y: np.ndarray, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap distribution of the sample mean (``n_resamples`` resamples with replacement)."""
    y = np.asarray(y, float)
    n = len(y)
    return np.array([y[rng.integers(0, n, n)].mean() for _ in range(n_resamples)])


def bootstrap_mean_diff(
    y_t: np.ndarray, y_c: np.ndarray, n_resamples: int = 1000, seed: int = 0, alpha: float = 0.05
) -> dict[str, Any]:
    """Percentile bootstrap CI for mean(y_t) - mean(y_c) and mean(y_t)/mean(y_c) - 1.

    Arms are resampled independently (stratified bootstrap), matching the randomised design.
    """
    rng = np.random.default_rng(seed)
    bt = bootstrap_means(y_t, n_resamples, rng)
    bc = bootstrap_means(y_c, n_resamples, rng)
    diff, rel = bt - bc, bt / bc - 1
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        "abs_effect": float(np.mean(y_t) - np.mean(y_c)),
        "se": float(diff.std(ddof=1)),
        "ci_low": float(np.percentile(diff, lo)),
        "ci_high": float(np.percentile(diff, hi)),
        "rel_effect": float(np.mean(y_t) / np.mean(y_c) - 1),
        "rel_ci_low": float(np.percentile(rel, lo)),
        "rel_ci_high": float(np.percentile(rel, hi)),
        "n_resamples": n_resamples,
        "bootstrap_mean_skewness": float(
            ((bc - bc.mean()) ** 3).mean() / bc.std() ** 3 if bc.std() > 0 else 0.0
        ),
    }
