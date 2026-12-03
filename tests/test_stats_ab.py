"""Unit tests for stats/: ab_test, cuped, delta_method, bootstrap, multiple_testing, srm."""

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from adlift.stats.ab_test import (
    levene_test,
    mann_whitney,
    relative_effect,
    shapiro_subsample,
    welch_test,
)
from adlift.stats.bootstrap import bootstrap_mean_diff
from adlift.stats.cuped import cuped_adjust, cuped_estimate, regression_adjusted_estimate
from adlift.stats.delta_method import naive_ratio_variance, ratio_and_variance, ratio_metric_test
from adlift.stats.multiple_testing import benjamini_hochberg, holm
from adlift.stats.srm import srm_by_group, srm_test


def _rct(n=40_000, effect=0.3, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t = rng.integers(0, 2, n)
    y = 1.0 + 0.8 * x + effect * t + rng.normal(size=n)
    return y, x, t


def test_welch_matches_scipy() -> None:
    y, _, t = _rct()
    est = welch_test(y[t == 1], y[t == 0])
    ref = stats.ttest_ind(y[t == 1], y[t == 0], equal_var=False)
    assert est.p_value == pytest.approx(ref.pvalue, rel=1e-8)
    ci = ref.confidence_interval()
    assert (est.ci_low, est.ci_high) == pytest.approx((ci.low, ci.high), rel=1e-8)


def test_relative_effect_delta_method_vs_simulation() -> None:
    rng = np.random.default_rng(1)
    mt, mc, st, sc = 1.1, 1.0, 0.01, 0.01
    draws = rng.normal(mt, st, 200_000) / rng.normal(mc, sc, 200_000) - 1
    rel, se = relative_effect(mt, st**2, mc, sc**2)
    assert rel == pytest.approx(0.1)
    assert se == pytest.approx(draws.std(), rel=0.02)


def test_ci_coverage_welch() -> None:
    """PRD test_ci_coverage: repeated draws -> 95% CI coverage within [0.93, 0.97]."""
    rng = np.random.default_rng(2)
    hits = 0
    for _ in range(1000):
        yt = rng.binomial(1, 0.12, 4000).astype(float)
        yc = rng.binomial(1, 0.10, 4000).astype(float)
        est = welch_test(yt, yc)
        hits += est.ci_low <= 0.02 <= est.ci_high
    assert 0.93 <= hits / 1000 <= 0.97


def test_cuped_reduces_variance() -> None:
    """PRD test_cuped_reduces_variance."""
    y, x, t = _rct()
    raw = welch_test(y[t == 1], y[t == 0])
    cup = cuped_estimate(y, x, t)
    assert cup.se < raw.se
    assert np.var(cuped_adjust(y, x)) < np.var(y)
    assert cup.abs_effect == pytest.approx(0.3, abs=4 * cup.se)


def test_regression_adjustment_matches_statsmodels() -> None:
    y, x, t = _rct()
    xc = x - x.mean()
    X = sm.add_constant(np.column_stack([t, xc, xc * t]))
    ref = sm.OLS(y, X).fit(cov_type="HC1")
    est = regression_adjusted_estimate(y, t, x)
    assert est.abs_effect == pytest.approx(ref.params[1], rel=1e-9)
    assert est.se == pytest.approx(ref.bse[1], rel=1e-9)
    assert est.control_mean == pytest.approx(ref.params[0], rel=1e-9)


def test_regression_adjustment_close_to_cuped() -> None:
    y, x, t = _rct(seed=5)
    assert regression_adjusted_estimate(y, t, x).se == pytest.approx(
        cuped_estimate(y, x, t).se, rel=0.02
    )


def _clustered_ratio(n_users, seed, p=0.05):
    rng = np.random.default_rng(seed)
    imps = rng.poisson(20, n_users) + 1
    p_user = np.clip(rng.beta(1, 19, n_users), 0, 1)  # strong per-user heterogeneity
    clicks = rng.binomial(imps, p_user)
    return clicks, imps


def test_delta_method_vs_bootstrap() -> None:
    """PRD test_delta_method_vs_bootstrap: delta SE ~= user-level bootstrap SE."""
    clicks, imps = _clustered_ratio(20_000, 3)
    _, var = ratio_and_variance(clicks, imps)
    rng = np.random.default_rng(4)
    boots = []
    for _ in range(500):
        idx = rng.integers(0, len(clicks), len(clicks))
        boots.append(clicks[idx].sum() / imps[idx].sum())
    assert np.sqrt(var) == pytest.approx(np.std(boots, ddof=1), rel=0.1)
    # Naive iid-impression SE is too small under per-user heterogeneity.
    assert np.sqrt(naive_ratio_variance(clicks, imps)) < 0.8 * np.sqrt(var)


def test_ratio_metric_test_structure() -> None:
    ct, it = _clustered_ratio(10_000, 6)
    cc, ic = _clustered_ratio(10_000, 7)
    res = ratio_metric_test(ct, it, cc, ic, metric="ctr")
    assert res["delta"].abs_effect == pytest.approx(ct.sum() / it.sum() - cc.sum() / ic.sum())
    assert res["se_ratio_delta_over_naive"] > 1


def test_bootstrap_matches_welch_for_mean() -> None:
    y, _, t = _rct(n=20_000)
    b = bootstrap_mean_diff(y[t == 1], y[t == 0], n_resamples=400, seed=1)
    w = welch_test(y[t == 1], y[t == 0])
    assert b["se"] == pytest.approx(w.se, rel=0.12)
    assert b["ci_low"] < w.abs_effect < b["ci_high"]


def test_mann_whitney_levene_shapiro() -> None:
    rng = np.random.default_rng(8)
    a, b = rng.lognormal(0, 1, 3000), rng.lognormal(0.1, 1, 3000)
    mw = mann_whitney(b, a)
    assert mw["p_value"] < 0.05 and mw["prob_superiority"] > 0.5
    lev = levene_test(rng.normal(0, 1, 3000), rng.normal(0, 2, 3000))
    assert lev["p_value"] < 1e-6
    sh = shapiro_subsample(a, 2000, rng)
    assert sh["p_value"] < 1e-6 and sh["n"] == 2000


@pytest.mark.parametrize("fn,method", [(holm, "holm"), (benjamini_hochberg, "fdr_bh")])
def test_multiple_testing_matches_statsmodels(fn, method) -> None:
    p = np.array([0.001, 0.04, 0.03, 0.2, 0.012, 0.5])
    assert np.allclose(fn(p), multipletests(p, method=method)[1])


def test_srm() -> None:
    assert srm_test(50_000, 50_100)["passed"]
    bad = srm_test(50_000, 51_500)
    assert not bad["passed"] and bad["p_value"] < 0.001
    import pandas as pd

    df = pd.DataFrame({"device": ["a"] * 4 + ["b"] * 4, "treatment": [1, 0] * 4})
    assert len(srm_by_group(df, "device")) == 2
