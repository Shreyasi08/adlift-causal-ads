"""Two-sample tests for A/B experiments: Welch t / z, Mann-Whitney, Levene, Shapiro.

Effects are reported as treatment - control (absolute) and treatment / control - 1
(relative, with a delta-method CI that accounts for uncertainty in both arm means).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import stats


@dataclass
class EffectEstimate:
    """Absolute and relative treatment effect with CIs."""

    metric: str
    method: str
    control_mean: float
    treatment_mean: float
    abs_effect: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    rel_effect: float
    rel_se: float
    rel_ci_low: float
    rel_ci_high: float
    n_control: int
    n_treatment: int

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict form (JSON-serialisable)."""
        return asdict(self)


def relative_effect(
    mt: float, var_mt: float, mc: float, var_mc: float, cov: float = 0.0
) -> tuple[float, float]:
    """Relative effect mt/mc - 1 and its delta-method SE.

    ``var_mt`` / ``var_mc`` are variances of the (estimated) arm means and ``cov`` their
    covariance (0 for independent arms).
    """
    rel = mt / mc - 1
    var = var_mt / mc**2 + mt**2 * var_mc / mc**4 - 2 * mt * cov / mc**3
    return float(rel), float(np.sqrt(max(var, 0.0)))


def effect_from_moments(
    metric: str,
    method: str,
    mt: float,
    var_mt: float,
    nt: int,
    mc: float,
    var_mc: float,
    nc: int,
    alpha: float = 0.05,
    df: float | None = None,
) -> EffectEstimate:
    """Build an :class:`EffectEstimate` from arm means and the variances of those means.

    Uses a t reference distribution with ``df`` degrees of freedom (normal if ``None``).
    """
    diff = mt - mc
    se = float(np.sqrt(var_mt + var_mc))
    dist = stats.norm if df is None else stats.t(df)
    q = dist.ppf(1 - alpha / 2)
    p = float(2 * dist.sf(abs(diff) / se)) if se > 0 else float("nan")
    rel, rel_se = relative_effect(mt, var_mt, mc, var_mc)
    zq = stats.norm.ppf(1 - alpha / 2)
    return EffectEstimate(
        metric,
        method,
        float(mc),
        float(mt),
        float(diff),
        se,
        float(diff - q * se),
        float(diff + q * se),
        p,
        rel,
        rel_se,
        rel - zq * rel_se,
        rel + zq * rel_se,
        int(nc),
        int(nt),
    )


def welch_test(
    y_t: np.ndarray,
    y_c: np.ndarray,
    metric: str = "",
    alpha: float = 0.05,
    method: str = "welch",
) -> EffectEstimate:
    """Welch's unequal-variance t-test (equals the unpooled two-proportion z-test for 0/1 data
    up to the t vs normal quantile, which coincide at large N)."""
    y_t, y_c = np.asarray(y_t, float), np.asarray(y_c, float)
    nt, nc = len(y_t), len(y_c)
    vt, vc = y_t.var(ddof=1) / nt, y_c.var(ddof=1) / nc
    df = (vt + vc) ** 2 / (vt**2 / (nt - 1) + vc**2 / (nc - 1))
    return effect_from_moments(metric, method, y_t.mean(), vt, nt, y_c.mean(), vc, nc, alpha, df)


def mann_whitney(y_t: np.ndarray, y_c: np.ndarray) -> dict[str, float]:
    """Mann-Whitney U test (two-sided, asymptotic).

    Tests stochastic ordering, *not* a difference in means; reports P(Y_t > Y_c) + 0.5 P(tie).
    """
    res = stats.mannwhitneyu(y_t, y_c, alternative="two-sided", method="asymptotic")
    return {
        "u_statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "prob_superiority": float(res.statistic / (len(y_t) * len(y_c))),
    }


def levene_test(y_t: np.ndarray, y_c: np.ndarray) -> dict[str, float]:
    """Brown-Forsythe / Levene test (median-centred) for equal variances."""
    res = stats.levene(y_t, y_c, center="median")
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "var_ratio_t_over_c": float(np.var(y_t, ddof=1) / np.var(y_c, ddof=1)),
    }


def shapiro_subsample(y: np.ndarray, n: int, rng: np.random.Generator) -> dict[str, float]:
    """Shapiro-Wilk on a random subsample of size ``n`` (Shapiro is defined for n <= 5000)."""
    sample = rng.choice(np.asarray(y, float), size=min(n, len(y)), replace=False)
    res = stats.shapiro(sample)
    return {
        "n": int(len(sample)),
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "skewness": float(stats.skew(y)),
        "excess_kurtosis": float(stats.kurtosis(y)),
    }
