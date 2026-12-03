"""M1 acceptance tests for the viewer simulator."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chisquare

from adlift.config import load_config
from adlift.simulate.viewers import assign_treatment, simulate_viewer_experiment
from adlift.stats.balance import balance_table

COVARIATES = [
    "device",
    "age_bucket",
    "is_new_viewer",
    "content_affinity",
    "pre_watch_minutes",
    "pre_ad_clicks",
    "pre_converted",
    "ad_frequency",
]


def _cfg(n: int, **viewer_overrides) -> dict:
    cfg = copy.deepcopy(load_config("sim_config"))
    cfg["viewers"]["n_viewers"] = n
    cfg["viewers"].update(viewer_overrides)
    return cfg


@pytest.fixture(scope="module")
def sim():
    return simulate_viewer_experiment(_cfg(200_000))


@pytest.fixture(scope="module")
def sim_srm():
    return simulate_viewer_experiment(_cfg(200_000, inject_srm=True))


def _srm_pvalue(treatment: pd.Series) -> float:
    n1 = int(treatment.sum())
    n = len(treatment)
    return float(chisquare([n1, n - n1], [n / 2, n / 2]).pvalue)


def test_seed_reproducibility() -> None:
    a = simulate_viewer_experiment(_cfg(20_000))
    b = simulate_viewer_experiment(_cfg(20_000))
    pd.testing.assert_frame_equal(a.viewers, b.viewers)
    pd.testing.assert_frame_equal(a.panel, b.panel)
    pd.testing.assert_frame_equal(a.truth.per_viewer, b.truth.per_viewer)
    c = simulate_viewer_experiment(_cfg(20_000), seed=123)
    assert not a.panel["clicks"].equals(c.panel["clicks"])


def test_assignment_is_deterministic_hash() -> None:
    ids = np.arange(100_000)
    t = assign_treatment(ids, seed=1)
    assert np.array_equal(t, assign_treatment(ids, seed=1))
    assert abs(t.mean() - 0.5) < 0.01
    assert not np.array_equal(t, assign_treatment(ids, seed=2))


def test_randomization_balance(sim) -> None:
    bal = balance_table(sim.viewers, COVARIATES)
    assert bal["smd"].abs().max() < 0.02, bal.sort_values("smd", key=abs).tail()


def test_no_srm_by_default(sim) -> None:
    assert sim.n_dropped_srm == 0
    assert _srm_pvalue(sim.viewers["treatment"]) > 0.01


def test_inject_srm_is_detectable(sim, sim_srm) -> None:
    v = sim_srm.viewers
    assert sim_srm.n_dropped_srm > 0
    assert _srm_pvalue(v["treatment"]) < 0.01
    assert _srm_pvalue(v.loc[v["device"] == "ctv", "treatment"]) < 1e-10
    # The bug only removes rows: everyone else is untouched.
    kept = sim.viewers.set_index("viewer_id").loc[v["viewer_id"]]
    assert np.array_equal(kept["pre_ad_clicks"].to_numpy(), v["pre_ad_clicks"].to_numpy())


def test_true_effect_calibration(sim) -> None:
    ate = sim.truth.ate_by_week.set_index("horizon")["lift_rel"]
    assert abs(ate["week_1"] - 0.06) <= 0.005
    assert abs(ate["steady_state"] - 0.025) <= 0.005
    weekly = ate[["week_1", "week_2", "week_3", "week_4"]].to_numpy()
    assert np.all(np.diff(weekly) < 0) and weekly[-1] > ate["steady_state"]


def test_heterogeneity_pattern(sim) -> None:
    seg = sim.truth.ate_by_segment
    lift = seg[seg.horizon == "steady_state"].set_index(["segment", "value"])["lift_rel"]
    assert lift["device", "mobile"] > lift["device", "desktop"] > lift["device", "ctv"]
    assert (
        min(lift["age_bucket", "18-24"], lift["age_bucket", "25-34"]) > lift["age_bucket", "35-44"]
    )
    assert lift["is_new_viewer", "True"] > lift["is_new_viewer", "False"]
    assert (
        min(lift["content_affinity", "gaming"], lift["content_affinity", "lifestyle"])
        > lift["content_affinity", "news"]
    )
    assert abs(lift["device_x_age", "desktop|45-54"]) < 0.002
    assert abs(lift["device_x_age", "desktop|55+"]) < 0.002
    assert lift["device_x_age", "ctv|55+"] < 0


def test_fatigue_heavy_viewers_decay_faster(sim) -> None:
    seg = sim.truth.ate_by_segment
    seg = seg[seg.segment == "is_heavy_viewer"].set_index(["value", "horizon"])["lift_rel"]

    def premium_retained(v: str) -> float:  # share of the week-1 novelty premium left in week 4
        return (seg[v, "week_4"] - seg[v, "steady_state"]) / (
            seg[v, "week_1"] - seg[v, "steady_state"]
        )

    assert premium_retained("True") < premium_retained("False")


def test_simulated_outcomes_match_truth(sim) -> None:
    """Realised weekly conversion rates agree with the closed-form truth (within 4 SE)."""
    panel = sim.panel.merge(sim.viewers[["viewer_id", "treatment"]], on="viewer_id")
    truth = sim.truth.ate_by_week.set_index("horizon")
    for week in range(1, 5):
        wk = panel[panel.week == week]
        for arm, col in ((0, "p0"), (1, "p1")):
            x = (wk.loc[wk.treatment == arm, "conversions"] > 0).to_numpy(float)
            # Truth is the population mean; arms are random halves, so compare within 4 SE.
            assert abs(x.mean() - truth.loc[f"week_{week}", col]) < 4 * x.std() / np.sqrt(len(x))


def test_baseline_rates_within_sanity_ranges(sim) -> None:
    ctrl = sim.viewers[sim.viewers.treatment == 0]
    observed = {
        "ctr": ctrl.clicks.sum() / ctrl.impressions.sum(),
        "conversion_rate_4wk": ctrl.converted.mean(),
        "skip_rate": ctrl.skips.sum() / ctrl.impressions.sum(),
        "vtr": ctrl.completed_views.sum() / ctrl.impressions.sum(),
    }
    for metric, (lo, hi) in load_config("sim_config")["viewers"]["sanity_ranges"].items():
        assert lo <= observed[metric] <= hi, (metric, observed[metric])


def test_fatigue_only_erodes_novelty(sim) -> None:
    """Every viewer's week-4 logit effect lies between its steady state and its week-1 effect."""
    pv = sim.truth.per_viewer
    lo = np.minimum(pv.true_tau_logit_inf, pv.true_tau_logit_week1)
    hi = np.maximum(pv.true_tau_logit_inf, pv.true_tau_logit_week1)
    assert ((pv.true_tau_logit_week4 >= lo - 1e-15) & (pv.true_tau_logit_week4 <= hi + 1e-15)).all()
    # Steady state depends only on h(x), not on exposure: heavy and light viewers with the
    # same h share the same steady-state logit effect.
    ratio = pv.true_tau_logit_inf[pv.true_h != 0] / pv.true_h[pv.true_h != 0]
    assert np.allclose(ratio, ratio.iloc[0])
