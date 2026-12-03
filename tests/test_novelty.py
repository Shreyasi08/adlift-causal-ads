"""Tests for M4 novelty/fatigue functions."""

import numpy as np
import pandas as pd
import pytest

from adlift.analysis.novelty import (
    bootstrap_decay,
    decay_curve,
    fit_decay,
    fit_decay_fixed_lambda,
    history_cells,
    holdout_resolution,
    lifts_from_counts,
    strip_private,
    weekly_effects,
    weekly_matrix,
)


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n, w = 200_000, 4
    t = rng.random(n) < 0.5
    p = np.array([0.02, 0.02, 0.02, 0.02])
    lift = decay_curve(np.arange(1, w + 1), 0.05, 0.20, 0.8)
    y = (rng.random((n, w)) < p * np.where(t[:, None], 1 + lift, 1)).astype(np.int8)
    return y, t


def test_weekly_matrix_alignment():
    viewers = pd.DataFrame({"viewer_id": [1, 2, 5]})
    panel = pd.DataFrame(
        {"viewer_id": [5, 1, 2, 5], "week": [1, 2, 2, 2], "conversions": [3, 1, 0, 2]}
    )
    m = weekly_matrix(viewers, panel, "conversions")
    assert m.tolist() == [[0, 1], [0, 0], [3, 2]]


def test_cells_reproduce_weekly_lifts(toy):
    y, t = toy
    cells = history_cells(y, t)
    assert cells["count_t"].sum() == t.sum() and cells["count_c"].sum() == (~t).sum()
    from_cells = lifts_from_counts(cells["count_t"], cells["count_c"], cells["patterns"])
    direct = [w["rel_effect"] for w in weekly_effects(y, t)]
    np.testing.assert_allclose(from_cells, direct, rtol=1e-10)


def test_fit_decay_recovers_exact_curve():
    lifts = decay_curve(np.arange(1, 5), 0.025, 0.06, 0.9)
    f = fit_decay(lifts, np.full(4, 0.01))
    assert f["tau_inf"] == pytest.approx(0.025, abs=1e-6)
    assert f["tau_0"] == pytest.approx(0.06, abs=1e-6)
    assert f["lambda"] == pytest.approx(0.9, abs=1e-4)
    assert f["residual_df"] == 1 and not f["any_param_at_bound"]


def test_fixed_lambda_fit_is_linear_and_vectorised():
    weeks = np.arange(1, 5)
    a = decay_curve(weeks, 0.03, 0.08, 1.2)
    b = decay_curve(weeks, -0.01, 0.02, 1.2)
    se = np.array([0.01, 0.02, 0.02, 0.03])
    np.testing.assert_allclose(fit_decay_fixed_lambda(a, se, 1.2), [0.03, 0.08], atol=1e-12)
    both = fit_decay_fixed_lambda(np.vstack([a, b]), se, 1.2)
    np.testing.assert_allclose(both, [[0.03, 0.08], [-0.01, 0.02]], atol=1e-12)


def test_bootstrap_shape_and_seed(toy):
    y, t = toy
    cells = history_cells(y, t)
    se = np.array([w["rel_se"] for w in weekly_effects(y, t)])
    b1 = bootstrap_decay(cells, se, 50, 7, (0.05, 5.0))
    b2 = bootstrap_decay(cells, se, 50, 7, (0.05, 5.0))
    assert len(b1) == 50 and {"tau_inf", "tau_0", "lambda", "lift_week4"} <= set(b1.columns)
    pd.testing.assert_frame_equal(b1, b2)
    # Bootstrap SD of the weekly lift approximates the analytic (delta-method) SE.
    sd = b1["lift_week1"].std(ddof=1)
    assert 0.6 * se[0] < sd < 1.6 * se[0]


def test_holdout_resolution_halfwidth():
    acfg = {
        "alpha": 0.05,
        "holdout": {
            "launch_population": 20_000_000,
            "share": 0.05,
            "window_weeks": 4,
            "burn_in_weeks": 4,
        },
    }
    h = holdout_resolution((-0.04, 0.2), 0.025, acfg, 0.025)
    assert 0.005 < h["holdout_expected_ci_half_width"] < 0.03
    assert h["precision_gain_factor"] > 1


def test_strip_private():
    assert strip_private({"a": 1, "_b": 2, "c": [{"_d": 1, "e": 2}]}) == {"a": 1, "c": [{"e": 2}]}


def test_lambda_sensitivity_recovers_tau_inf_at_true_lambda():
    from adlift.analysis.novelty import lambda_sensitivity, sensitivity_summary

    weeks = np.arange(1, 5)
    lifts = decay_curve(weeks, 0.025, 0.06, 1.0)
    se = np.full(4, 0.01)
    boot = lifts + np.random.default_rng(1).normal(0, 0.01, (400, 4))
    rows = lambda_sensitivity(lifts, se, boot, np.array([0.5, 1.0, 2.0]), {"zero": 0.0}, 0.05)
    at_true = rows[1]
    assert at_true["tau_inf"] == pytest.approx(0.025, abs=1e-10)
    assert at_true["tau_inf_ci_low"] < 0.025 < at_true["tau_inf_ci_high"]
    assert 0 <= at_true["p_tau_inf_gt"]["zero"] <= 1
    summ = sensitivity_summary(rows, (0.5, 2.0))
    assert summ["tau_inf_min"] <= 0.025 <= summ["tau_inf_max"]


def test_implied_true_lambda_exact_curve():
    from adlift.validation.recovery import implied_true_lambda

    w = decay_curve(np.arange(1, 5), 0.025, 0.06, 0.95)
    out = implied_true_lambda(list(w), 0.025)
    assert out["anchored"] == pytest.approx(0.95, abs=1e-4)
    assert out["free"] == pytest.approx(0.95, abs=1e-3)
