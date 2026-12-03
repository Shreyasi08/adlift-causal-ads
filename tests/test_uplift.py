"""Tests for uplift evaluation, policy and learners."""

import numpy as np
import pandas as pd
import pytest

from adlift.uplift.evaluation import binned_effects, tau_metrics, uplift_at_k, uplift_curve
from adlift.uplift.policy import (
    estimated_policy_profit,
    profit_curve,
    threshold_policy,
    top_fraction_policy,
    true_policy_profit,
)


@pytest.fixture(scope="module")
def experiment():
    """Randomized experiment where tau depends on x: half the units have a large effect."""
    rng = np.random.default_rng(42)
    n = 400_000
    x = rng.random(n)
    tau = np.where(x > 0.5, 0.04, -0.01)
    t = rng.random(n) < 0.5
    y = (rng.random(n) < 0.05 + t * tau).astype(float)
    return x, tau, t, y


def test_qini_random_baseline(experiment):
    x, tau, t, y = experiment
    rng = np.random.default_rng(0)
    coefs = [uplift_curve(y, t, rng.random(len(y)))["qini_coefficient"] for _ in range(5)]
    oracle = uplift_curve(y, t, tau)["qini_coefficient"]
    assert abs(np.mean(coefs)) < 0.1 * oracle


def test_good_ranking_beats_random_and_bad(experiment):
    x, tau, t, y = experiment
    good = uplift_curve(y, t, x)
    bad = uplift_curve(y, t, -x)
    assert good["qini_coefficient"] > 0 > bad["qini_coefficient"]
    assert good["auuc"] > bad["auuc"]
    # Curve endpoints equal the overall effect, whatever the ranking.
    assert good["uplift"][-1] == pytest.approx(bad["uplift"][-1])
    assert good["uplift"][0] == 0.0


def test_uplift_curve_endpoint_is_ate(experiment):
    x, tau, t, y = experiment
    c = uplift_curve(y, t, x)
    ate = y[t].mean() - y[~t].mean()
    assert c["uplift"][-1] == pytest.approx(ate)


def test_uplift_at_k_targets_high_effect_units(experiment):
    x, tau, t, y = experiment
    top = uplift_at_k(y, t, x, 0.3)
    assert top["n"] == int(0.3 * len(y))
    assert top["ci_low"] < 0.04 < top["ci_high"]


def test_binned_effects_with_truth(experiment):
    x, tau, t, y = experiment
    rows = binned_effects(y, t, x, n_bins=4, tau_true=tau)
    assert [r["bin"] for r in rows] == [1, 2, 3, 4]
    assert rows[0]["mean_true"] == pytest.approx(-0.01, abs=1e-3)
    assert rows[-1]["mean_true"] == pytest.approx(0.04, abs=1e-3)


def test_tau_metrics():
    rng = np.random.default_rng(1)
    true = rng.normal(0, 1, 10_000)
    m = tau_metrics(true + rng.normal(0, 0.1, 10_000), true)
    assert m["spearman"] > 0.98 and m["rmse"] < 0.15 < m["rmse_constant_ate"]
    perfect = tau_metrics(true, true)
    assert perfect["rmse"] == 0 and perfect["spearman"] == pytest.approx(1)


def test_policy_profit_estimated_vs_true(experiment):
    x, tau, t, y = experiment
    value, cost = 10.0, np.full(len(y), 0.05)
    pi = threshold_policy(tau, value, cost)
    assert pi.mean() == pytest.approx(0.5, abs=0.01)
    truth = true_policy_profit(pi, tau, value, cost)
    est = estimated_policy_profit(pi, y, t, value, cost)
    assert abs(est["profit_per_viewer"] - truth) < 3 * est["se"]
    none = estimated_policy_profit(np.zeros(len(y), bool), y, t, value, cost)
    assert none["profit_per_viewer"] == 0.0
    # Targeting only positive-effect units beats treating everyone.
    assert truth > true_policy_profit(np.ones(len(y), bool), tau, value, cost)


def test_profit_curve_matches_pointwise(experiment):
    x, tau, t, y = experiment
    value, cost = 10.0, np.full(len(y), 0.05)
    fr = np.array([0.0, 0.25, 0.5, 1.0])
    c = profit_curve(x, value, cost, fr, y=y, t=t, tau_true=tau)
    for f, est, tr in zip(fr[1:], c["estimated_profit"][1:], c["true_profit"][1:], strict=True):
        pi = top_fraction_policy(x, f)
        assert est == pytest.approx(
            estimated_policy_profit(pi, y, t, value, cost)["profit_per_viewer"]
        )
        assert tr == pytest.approx(true_policy_profit(pi, tau, value, cost))
    assert c["true_profit"][0] == 0.0


def test_learners_recover_sign_of_heterogeneity():
    from adlift.uplift.learners import make_learner

    rng = np.random.default_rng(3)
    n = 60_000
    X = rng.random((n, 3)).astype(np.float32)
    tau = np.where(X[:, 0] > 0.5, 0.15, -0.05)
    t = (rng.random(n) < 0.5).astype(int)
    y = (rng.random(n) < 0.2 + t * tau).astype(float)
    ucfg = {
        "lgbm": {
            "n_estimators": 100,
            "learning_rate": 0.1,
            "num_leaves": 7,
            "min_child_samples": 200,
            "verbose": -1,
        },
        "causal_forest": {"n_estimators": 48, "min_samples_leaf": 200, "max_samples": 0.3, "cv": 2},
    }
    for name in ("s", "t", "x", "causal_forest"):
        tau_hat = make_learner(name, ucfg, 0).fit(X, t, y).predict(X)
        hi, lo = tau_hat[X[:, 0] > 0.5].mean(), tau_hat[X[:, 0] <= 0.5].mean()
        assert hi > lo + 0.08, name


def test_feature_matrix_one_hot():
    from adlift.uplift.learners import feature_matrix

    df = pd.DataFrame({"d": ["a", "b", "a"], "x": [1.0, 2.0, 3.0]})
    X, names = feature_matrix(df, ["d"], ["x"])
    assert names == ["x", "d_a", "d_b"] and X.dtype == np.float32
    assert X[:, 1].tolist() == [1, 0, 1]


def test_qini_bootstrap_separates_good_from_random(experiment):
    from adlift.uplift.evaluation import qini_bootstrap

    x, tau, t, y = experiment
    rng = np.random.default_rng(5)
    out = qini_bootstrap(y, t, {"good": x, "random": rng.random(len(y))}, 30, 1)
    assert out["best_by_median"] == "good"
    assert out["models"]["good"]["ci_low"] > 0
    assert out["models"]["random"]["ci_low"] < 0 < out["models"]["random"]["ci_high"]
    assert out["diff_vs_best"]["random"]["ci_low"] > 0


def test_criteo_stratified_sample_keeps_rates():
    from adlift.data.criteo import stratified_sample

    rng = np.random.default_rng(7)
    n = 200_000
    df = pd.DataFrame(
        {
            "treatment": (rng.random(n) < 0.85).astype(np.int8),
            "visit": (rng.random(n) < 0.05).astype(np.int8),
        }
    )
    df["conversion"] = (df["visit"] * (rng.random(n) < 0.06)).astype(np.int8)
    s = stratified_sample(df, 0.1, 1)
    assert len(s) == pytest.approx(0.1 * n, rel=0.001)
    for c in ("treatment", "visit", "conversion"):
        assert s[c].mean() == pytest.approx(df[c].mean(), rel=0.01)


def test_exposure_iv_recovers_effect_on_exposed():
    from adlift.analysis.uplift_criteo import exposure_analysis

    rng = np.random.default_rng(8)
    n = 2_000_000
    t = rng.random(n) < 0.85
    active = rng.random(n) < 0.3  # exposure is selected: active users get exposed
    e = t & (active | (rng.random(n) < 0.02))
    base = np.where(active, 0.10, 0.02)
    y = rng.random(n) < base + 0.01 * e  # effect only on the exposed: +1 pp
    df = pd.DataFrame(
        {"treatment": t.astype(int), "exposure": e.astype(int), "visit": y.astype(int)}
    )
    out = exposure_analysis(df, ["visit"], 0.05)["outcomes"]["visit"]
    lo, hi = out["exposed_effect_iv_ci"]
    assert lo < 0.01 < hi
    # The naive exposed-vs-control comparison is badly biased by selection.
    assert out["naive_exposed_vs_control_abs"] > 0.03


def test_train_val_test_split_is_disjoint_and_stratified():
    from adlift.analysis.uplift_sim import train_val_test_split_viewers

    rng = np.random.default_rng(9)
    n = 50_000
    v = pd.DataFrame(
        {
            "viewer_id": np.arange(n),
            "treatment": (rng.random(n) < 0.5).astype(int),
            "device": rng.choice(["mobile", "desktop", "ctv"], n, p=[0.6, 0.25, 0.15]),
        }
    )
    ucfg = {
        "seed": 1,
        "train_n": 20_000,
        "val_n": 10_000,
        "test_n": 10_000,
        "stratify_by": ["treatment", "device"],
    }
    tr, va, te = train_val_test_split_viewers(v, ucfg)
    ids = [set(x["viewer_id"]) for x in (tr, va, te)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    for part in (tr, va, te):
        assert (part["device"] == "ctv").mean() == pytest.approx(0.15, abs=0.01)
