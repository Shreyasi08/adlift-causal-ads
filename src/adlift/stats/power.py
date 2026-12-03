"""Sample size, power and minimum detectable effect (normal approximation).

All functions return the size of the *control* group; the treatment group is
``ratio * n``. CUPED is handled through ``variance_reduction`` (= R^2 of the outcome on
pre-period covariates), which scales the outcome variance by ``1 - variance_reduction``.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def _z_alpha(alpha: float, two_sided: bool) -> float:
    return float(norm.ppf(1 - alpha / 2) if two_sided else norm.ppf(1 - alpha))


def _check_vr(variance_reduction: float) -> None:
    if not 0 <= variance_reduction < 1:
        raise ValueError("variance_reduction must be in [0, 1)")


def sample_size_mean_diff(
    delta: float,
    sd: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
    two_sided: bool = True,
    variance_reduction: float = 0.0,
) -> float:
    """Control-group n to detect an absolute difference ``delta`` in means with common sd."""
    _check_vr(variance_reduction)
    z = _z_alpha(alpha, two_sided) + norm.ppf(power)
    return float(z**2 * sd**2 * (1 - variance_reduction) * (1 + 1 / ratio) / delta**2)


def _var_term(p0: float, p1: float, ratio: float) -> float:
    return p0 * (1 - p0) + p1 * (1 - p1) / ratio


def sample_size_proportions(
    p0: float,
    relative_mde: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
    two_sided: bool = True,
    variance_reduction: float = 0.0,
) -> float:
    """Control-group n to detect a relative lift ``relative_mde`` on baseline rate ``p0``.

    Uses unpooled variances under the alternative (Wald test for a difference in proportions).
    """
    _check_vr(variance_reduction)
    p1 = p0 * (1 + relative_mde)
    if not 0 < p0 < 1 or not 0 < p1 < 1:
        raise ValueError("p0 and p0 * (1 + relative_mde) must lie in (0, 1)")
    z = _z_alpha(alpha, two_sided) + norm.ppf(power)
    return float(z**2 * _var_term(p0, p1, ratio) * (1 - variance_reduction) / (p1 - p0) ** 2)


def power_proportions(
    p0: float,
    relative_mde: float,
    n_control: float,
    alpha: float = 0.05,
    ratio: float = 1.0,
    two_sided: bool = True,
    variance_reduction: float = 0.0,
) -> float:
    """Power of the two-proportion Wald test (both rejection tails counted if two-sided)."""
    _check_vr(variance_reduction)
    p1 = p0 * (1 + relative_mde)
    se = np.sqrt(_var_term(p0, p1, ratio) * (1 - variance_reduction) / n_control)
    ncp = abs(p1 - p0) / se
    za = _z_alpha(alpha, two_sided)
    pw = norm.cdf(ncp - za)
    if two_sided:
        pw += norm.cdf(-ncp - za)
    return float(pw)


def mde_proportions(
    p0: float,
    n_control: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
    two_sided: bool = True,
    variance_reduction: float = 0.0,
) -> float:
    """Smallest positive relative lift detectable with the given control-group size."""

    def gap(rel: float) -> float:
        n = sample_size_proportions(p0, rel, alpha, power, ratio, two_sided, variance_reduction)
        return n - n_control

    upper = min(10.0, (1 - 1e-9) / p0 - 1)
    return float(brentq(gap, 1e-9, upper, xtol=1e-12))


def mde_mean_diff(
    sd: float,
    n_control: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
    two_sided: bool = True,
    variance_reduction: float = 0.0,
) -> float:
    """Smallest absolute mean difference detectable with the given control-group size."""
    _check_vr(variance_reduction)
    z = _z_alpha(alpha, two_sided) + norm.ppf(power)
    return float(z * sd * np.sqrt((1 - variance_reduction) * (1 + 1 / ratio) / n_control))
