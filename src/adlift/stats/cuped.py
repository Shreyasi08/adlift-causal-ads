"""CUPED (Deng et al., 2013) variance reduction with one or more pre-period covariates.

M2 needs only :func:`variance_reduction` for power analysis; the estimator itself is added in M3.
"""

from __future__ import annotations

import numpy as np


def _design(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x.reshape(-1, 1) if x.ndim == 1 else x
    return np.column_stack([np.ones(len(x)), x])


def variance_reduction(y: np.ndarray, x: np.ndarray) -> float:
    """Share of Var(y) removed by CUPED with covariates ``x``: the OLS R^2 of y on x.

    With one covariate this equals corr(y, x)^2. The CUPED-adjusted variance is
    ``(1 - R^2) * Var(y)``, so required sample size scales by the same factor.
    """
    y = np.asarray(y, dtype=float)
    X = _design(x)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    vy = y.var()
    return 0.0 if vy == 0 else float(max(0.0, 1 - resid.var() / vy))
