"""Power functions vs statsmodels (PRD §10 test_power_matches_statsmodels)."""

import numpy as np
import pytest
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from adlift.stats.cuped import variance_reduction
from adlift.stats.power import (
    mde_mean_diff,
    mde_proportions,
    power_proportions,
    sample_size_mean_diff,
    sample_size_proportions,
)

SM = NormalIndPower()


@pytest.mark.parametrize("ratio", [1.0, 0.5, 2.0])
@pytest.mark.parametrize("two_sided", [True, False])
def test_mean_diff_matches_statsmodels(ratio: float, two_sided: bool) -> None:
    delta, sd = 0.3, 1.7
    ours = sample_size_mean_diff(delta, sd, ratio=ratio, two_sided=two_sided)
    alt = "two-sided" if two_sided else "larger"
    sm = SM.solve_power(delta / sd, alpha=0.05, power=0.8, ratio=ratio, alternative=alt)
    # statsmodels' two-sided power also counts the far tail (negligible), hence rtol.
    assert ours == pytest.approx(sm, rel=1e-3)


def test_mde_mean_diff_inverts_sample_size() -> None:
    n = sample_size_mean_diff(0.25, 2.0, variance_reduction=0.3)
    assert mde_mean_diff(2.0, n, variance_reduction=0.3) == pytest.approx(0.25, rel=1e-9)


@pytest.mark.parametrize("p0,rel", [(0.025, 0.02), (0.1, 0.05), (0.4, 0.1)])
def test_proportions_match_statsmodels(p0: float, rel: float) -> None:
    p1 = p0 * (1 + rel)
    ours = sample_size_proportions(p0, rel)
    # Same test, expressed as a standardised effect for statsmodels' normal power solver.
    d = (p1 - p0) / np.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / 2)
    assert ours == pytest.approx(SM.solve_power(d, alpha=0.05, power=0.8), rel=1e-3)
    # Cohen's h (arcsine) parameterisation agrees closely for small effects.
    h = proportion_effectsize(p1, p0)
    assert ours == pytest.approx(SM.solve_power(h, alpha=0.05, power=0.8), rel=0.02)


def test_power_matches_statsmodels_and_target() -> None:
    p0, rel = 0.025, 0.02
    n = sample_size_proportions(p0, rel)
    assert power_proportions(p0, rel, n) == pytest.approx(0.8, abs=1e-4)
    p1 = p0 * (1 + rel)
    d = (p1 - p0) / np.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / 2)
    assert power_proportions(p0, rel, 1e6) == pytest.approx(
        SM.power(d, nobs1=1e6, alpha=0.05), rel=1e-6
    )


def test_cuped_scales_sample_size_and_mde() -> None:
    n0 = sample_size_proportions(0.025, 0.02)
    n1 = sample_size_proportions(0.025, 0.02, variance_reduction=0.2)
    assert n1 == pytest.approx(0.8 * n0)
    assert mde_proportions(0.025, n0) == pytest.approx(0.02, rel=1e-6)
    assert mde_proportions(0.025, n0, variance_reduction=0.2) < 0.02


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        sample_size_proportions(0.025, 0.02, variance_reduction=1.0)
    with pytest.raises(ValueError):
        sample_size_proportions(0.9, 0.2)


def test_variance_reduction_equals_corr_squared() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal(50_000)
    y = 0.6 * x + rng.standard_normal(50_000)
    assert variance_reduction(y, x) == pytest.approx(np.corrcoef(x, y)[0, 1] ** 2, rel=1e-9)
    assert variance_reduction(y, rng.standard_normal(50_000)) < 1e-3
    assert variance_reduction(x, x) == pytest.approx(1.0)
