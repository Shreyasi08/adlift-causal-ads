"""Delta-method inference for ratio metrics (e.g. CTR = sum clicks / sum impressions).

The randomisation unit is the viewer, but a ratio metric's denominator is impressions.
Impressions from one viewer are correlated, so treating every impression as an independent
Bernoulli trial (the "naive" SE) understates the variance. The delta method uses per-viewer
sums (Deng et al., 2018):

    Var(R) ~= [Var(N) - 2 R Cov(N, D) + R^2 Var(D)] / (n * mean(D)^2)
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy import stats

from adlift.stats.ab_test import EffectEstimate, relative_effect


def ratio_and_variance(num: np.ndarray, den: np.ndarray) -> tuple[float, float]:
    """Ratio of sums sum(num)/sum(den) and its delta-method variance (unit-level data)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    n = len(num)
    mn, md = num.mean(), den.mean()
    r = mn / md
    vn, vd = num.var(ddof=1), den.var(ddof=1)
    cnd = np.cov(num, den, ddof=1)[0, 1]
    return float(r), float((vn - 2 * r * cnd + r**2 * vd) / (n * md**2))


def naive_ratio_variance(
    num: np.ndarray, den: np.ndarray, kind: Literal["binomial", "poisson"] = "binomial"
) -> float:
    """Variance assuming each denominator unit (impression) is independent.

    ``binomial`` for proportions (CTR, VTR, skip rate), ``poisson`` for event rates.
    """
    total_n, total_d = float(np.sum(num)), float(np.sum(den))
    r = total_n / total_d
    return r * (1 - r) / total_d if kind == "binomial" else total_n / total_d**2


def ratio_metric_test(
    num_t: np.ndarray,
    den_t: np.ndarray,
    num_c: np.ndarray,
    den_c: np.ndarray,
    metric: str = "",
    alpha: float = 0.05,
    naive_kind: Literal["binomial", "poisson"] = "binomial",
) -> dict[str, Any]:
    """Compare a ratio metric between arms with delta-method SEs; also report the naive SE."""
    rt, vt = ratio_and_variance(num_t, den_t)
    rc, vc = ratio_and_variance(num_c, den_c)
    q = stats.norm.ppf(1 - alpha / 2)
    diff = rt - rc
    se = float(np.sqrt(vt + vc))
    rel, rel_se = relative_effect(rt, vt, rc, vc)
    delta = EffectEstimate(
        metric,
        "delta_method",
        rc,
        rt,
        diff,
        se,
        diff - q * se,
        diff + q * se,
        float(2 * stats.norm.sf(abs(diff) / se)),
        rel,
        rel_se,
        rel - q * rel_se,
        rel + q * rel_se,
        len(num_c),
        len(num_t),
    )
    nvt, nvc = (
        naive_ratio_variance(num_t, den_t, naive_kind),
        naive_ratio_variance(num_c, den_c, naive_kind),
    )
    naive_se = float(np.sqrt(nvt + nvc))
    nrel, nrel_se = relative_effect(rt, nvt, rc, nvc)
    naive = EffectEstimate(
        metric,
        "naive_iid",
        rc,
        rt,
        diff,
        naive_se,
        diff - q * naive_se,
        diff + q * naive_se,
        float(2 * stats.norm.sf(abs(diff) / naive_se)),
        nrel,
        nrel_se,
        nrel - q * nrel_se,
        nrel + q * nrel_se,
        len(num_c),
        len(num_t),
    )
    return {"delta": delta, "naive": naive, "se_ratio_delta_over_naive": se / naive_se}
