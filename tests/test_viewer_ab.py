"""M3 analysis on small simulations (observable data only)."""

import copy

import numpy as np
import pytest

from adlift.analysis.viewer_ab import _noninferiority_p, key_results_table, run_viewer_ab
from adlift.config import load_config
from adlift.simulate.viewers import simulate_viewer_experiment
from adlift.validation.recovery import coverage_study, wilson_interval

ACFG = load_config("analysis_config")


def _sim(n, **over):
    cfg = copy.deepcopy(load_config("sim_config"))
    cfg["viewers"]["n_viewers"] = n
    cfg["viewers"].update(over)
    return simulate_viewer_experiment(cfg)


@pytest.fixture(scope="module")
def small_acfg():
    a = copy.deepcopy(ACFG)
    a["bootstrap"]["n_resamples"] = 50
    return a


@pytest.fixture(scope="module")
def res(small_acfg):
    return run_viewer_ab(_sim(60_000).viewers, small_acfg)


def test_run_viewer_ab_structure(res) -> None:
    for key in (
        "srm",
        "assumptions",
        "heavy_tail_organic_minutes",
        "variance_reduction",
        "primary",
        "ratio_metrics",
        "guardrails",
        "practical_significance",
        "segments",
    ):
        assert key in res
    assert res["srm"]["passed"]
    assert res["primary"]["method"] == ACFG["viewer_ab"]["primary_estimator"]
    assert len(res["guardrails"]["rows"]) == 3
    assert res["segments"]["n_tests"] == 5
    kr = key_results_table(res)
    assert {"metric", "rel_effect", "p_value"} <= set(kr.columns)


def test_organic_cuped_reduces_variance_a_lot(res) -> None:
    org = {e["method"]: e for e in res["variance_reduction"]["organic_minutes"]}
    assert org["cuped_pre_watch_minutes"]["variance_reduction"] > 0.5


def test_srm_halts_analysis(small_acfg) -> None:
    # 10% of treated CTV dropped; at 400k viewers the CTV-level SRM is unmistakable.
    out = run_viewer_ab(_sim(400_000, inject_srm=True).viewers, small_acfg)
    assert not out["srm"]["passed"] and "halted" in out


def test_noninferiority_p_direction() -> None:
    # Increase is harmful: estimate far below the bound -> tiny p (guardrail passes).
    assert _noninferiority_p(0.0, 0.001, 0.01, harm_is_increase=True) < 1e-10
    assert _noninferiority_p(0.02, 0.001, 0.01, harm_is_increase=True) > 0.99
    # Decrease is harmful (bound negative).
    assert _noninferiority_p(0.0, 0.001, -0.01, harm_is_increase=False) < 1e-10


def test_wilson_interval() -> None:
    lo, hi = wilson_interval(95, 100)
    assert lo < 0.95 < hi and 0.88 < lo and hi < 0.98


def test_coverage_study_runs() -> None:
    summary, reps = coverage_study(
        load_config("sim_config"), ACFG, n_sims=3, n_viewers=20_000, seed=7
    )
    assert set(summary.method) >= {"unadjusted (Welch)", "delta method", "naive iid-impression SE"}
    assert np.all((summary.coverage >= 0) & (summary.coverage <= 1))
    assert len(reps) == 3 * len(summary)


def test_segment_guardrails_flag_ctv_skip_breach(res) -> None:
    sg = res["segment_guardrails"]
    assert sg["n_tests"] == 9
    rows = {(r["device"], r["guardrail"]): r for r in sg["rows"]}
    ctv_skip = rows[("ctv", "skip_rate")]
    # True CTV skip effect is +3 pp vs a +1 pp threshold: a confirmed breach that fails.
    assert ctv_skip["breach_confirmed"] and not ctv_skip["passed"]
    assert "ctv:skip_rate" in sg["confirmed_breaches"]
    assert not rows[("mobile", "skip_rate")]["breach_confirmed"]


def test_srm_interpretation_wording() -> None:
    import importlib.util

    from adlift.config import PROJECT_ROOT

    spec = importlib.util.spec_from_file_location(
        "rp1", PROJECT_ROOT / "pipelines" / "run_phase1.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    srm = {
        "alpha": 0.001,
        "overall": {"p_value": 1e-9, "passed": False},
        "by_device": [
            {"device": "ctv", "p_value": 3e-43, "passed": False, "treatment_share": 0.474},
            {"device": "mobile", "p_value": 0.5, "passed": True, "treatment_share": 0.5},
        ],
    }
    text = mod.srm_interpretation(srm)
    assert "FAILS" in text and "ctv" in text and "mobile" not in text
