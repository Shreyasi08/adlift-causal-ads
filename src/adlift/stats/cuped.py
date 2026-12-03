"""Variance reduction with pre-period covariates: CUPED and regression adjustment.

* :func:`cuped_estimate` follows Deng et al. (2013): y_adj = y - (x - x_bar) theta with theta
  estimated on pooled data, then a Welch test on y_adj.
* :func:`regression_adjusted_estimate` is Lin's (2013) fully interacted OLS,
  y ~ T + Xc + T*Xc with centred covariates and HC1 robust SEs; the coefficient on T is the ATE.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from adlift.stats.ab_test import EffectEstimate, relative_effect, welch_test


def _as_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x.reshape(-1, 1) if x.ndim == 1 else x


def _design(x: np.ndarray) -> np.ndarray:
    x = _as_2d(x)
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


def cuped_adjust(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """CUPED-adjusted outcome y - (x - mean(x)) @ theta, theta from pooled OLS of y on x."""
    y = np.asarray(y, dtype=float)
    x = _as_2d(x)
    xc = x - x.mean(axis=0)
    theta, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(y)), xc]), y, rcond=None)
    return y - xc @ theta[1:]


def cuped_estimate(
    y: np.ndarray,
    x: np.ndarray,
    treatment: np.ndarray,
    metric: str = "",
    alpha: float = 0.05,
    method: str = "cuped",
) -> EffectEstimate:
    """CUPED treatment effect: Welch test on the CUPED-adjusted outcome.

    Theta is estimated on pooled (treatment + control) data. Covariates must be pre-treatment.
    """
    t = np.asarray(treatment) == 1
    y_adj = cuped_adjust(y, x)
    return welch_test(y_adj[t], y_adj[~t], metric=metric, alpha=alpha, method=method)


def regression_adjusted_estimate(
    y: np.ndarray,
    treatment: np.ndarray,
    x: np.ndarray,
    metric: str = "",
    alpha: float = 0.05,
    method: str = "regression_adjustment",
) -> EffectEstimate:
    """Lin (2013) interacted regression adjustment with HC1 robust standard errors.

    Model: y = a + tau*T + Xc b + T*Xc g + e, Xc centred at the pooled mean. tau is the ATE,
    a + tau and a are the covariate-adjusted arm means (at the pooled covariate mean).
    """
    y = np.asarray(y, dtype=float)
    t = (np.asarray(treatment) == 1).astype(float)
    xc = _as_2d(x)
    xc = xc - xc.mean(axis=0)
    X = np.column_stack([np.ones(len(y)), t, xc, xc * t[:, None]])
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    n, k = X.shape
    xe = X * resid[:, None]
    cov = xtx_inv @ (xe.T @ xe) @ xtx_inv * n / (n - k)  # HC1 sandwich

    a, tau = beta[0], beta[1]
    var_a, var_tau, cov_a_tau = cov[0, 0], cov[1, 1], cov[0, 1]
    # Arm means mc = a, mt = a + tau. Var(mt) = var_a + var_tau + 2 cov; Cov(mt, mc) = var_a + cov.
    mc, mt = a, a + tau
    var_mc, var_mt = var_a, var_a + var_tau + 2 * cov_a_tau
    nt, nc = int(t.sum()), int(n - t.sum())
    # Arm means are correlated through the shared intercept, so use the model covariance.
    q = stats.norm.ppf(1 - alpha / 2)
    se = float(np.sqrt(var_tau))
    rel, rel_se = relative_effect(mt, var_mt, mc, var_mc, cov=var_a + cov_a_tau)
    return EffectEstimate(
        metric,
        method,
        float(mc),
        float(mt),
        float(tau),
        se,
        float(tau - q * se),
        float(tau + q * se),
        float(2 * stats.norm.sf(abs(tau) / se)),
        rel,
        rel_se,
        rel - q * rel_se,
        rel + q * rel_se,
        nc,
        nt,
    )
