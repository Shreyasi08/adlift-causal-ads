import copy

import numpy as np
import pytest

from adlift.config import PROJECT_ROOT, load_config
from adlift.design import (
    estimate_design_inputs,
    extend_cumulative_rates,
    mde_by_duration,
    power_analysis,
    recommended_n_total,
)
from adlift.reporting import render_template
from adlift.simulate.viewers import simulate_viewer_experiment
from adlift.stats.power import sample_size_proportions

ACFG = load_config("analysis_config")


def test_recommended_n_rounds_up_with_buffer() -> None:
    assert recommended_n_total(3_075_496, 0.05, 100_000) == 3_300_000
    assert recommended_n_total(1_000_000, 0.0, 100_000) == 1_000_000


def test_power_analysis_consistent_with_power_functions() -> None:
    inputs = {"p0_primary": 0.025, "cuped_r2_primary": 0.1}
    res = power_analysis(inputs, ACFG)
    assert res["n_per_arm_unadjusted"] == int(np.ceil(sample_size_proportions(0.025, 0.02)))
    assert res["cuped_sample_size_saving"] == pytest.approx(0.1, abs=1e-5)
    assert res["n_total_recommended"] >= res["n_total_cuped"]
    assert res["mde_at_recommended_cuped"] <= 0.02
    assert res["power_at_recommended_cuped"] >= 0.8


def test_extrapolation_is_monotone_and_flags() -> None:
    rates, extra = extend_cumulative_rates([0.0066, 0.0131, 0.0191, 0.0251], 8)
    assert np.all(np.diff(rates) > 0) and rates[3] == pytest.approx(0.0251)
    assert extra.tolist() == [False] * 4 + [True] * 4
    dur = mde_by_duration([0.0066, 0.0131, 0.0191, 0.0251], 0.0, 3_300_000, ACFG)
    assert np.all(np.diff(dur["mde_cuped"]) < 0)


def test_design_inputs_use_control_arm_only() -> None:
    cfg = copy.deepcopy(load_config("sim_config"))
    cfg["viewers"]["n_viewers"] = 20_000
    sim = simulate_viewer_experiment(cfg)
    covs = ACFG["design"]["cuped_covariates"]
    inputs = estimate_design_inputs(sim.viewers, sim.panel, covs)
    ctrl = sim.viewers[sim.viewers.treatment == 0]
    assert inputs["n_control_viewers"] == len(ctrl)
    assert inputs["p0_primary"] == pytest.approx(ctrl.converted.mean())
    assert inputs["cumulative_conversion_by_week"][-1] == pytest.approx(ctrl.converted.mean())
    assert 0 <= inputs["cuped_r2_primary"] < 1


def test_render_template() -> None:
    assert render_template("n = {{ n }}, p = {{p}}", {"n": "3,300,000", "p": 0.5}) == (
        "n = 3,300,000, p = 0.5"
    )
    with pytest.raises(KeyError, match="missing"):
        render_template("{{ missing }}", {})


def test_design_doc_template_renders_with_all_keys() -> None:
    """Every placeholder in the design-doc template is supplied by the pipeline."""
    import re

    template = (PROJECT_ROOT / "reports" / "templates" / "experiment_design.md").read_text()
    source = (PROJECT_ROOT / "pipelines" / "run_design.py").read_text()
    for key in set(re.findall(r"\{\{\s*(\w+)\s*\}\}", template)):
        assert f'"{key}"' in source, key


def test_configured_n_meets_power_requirement() -> None:
    """sim_config n_viewers must cover the CUPED-adjusted requirement (recorded by make design)."""
    import json

    path = PROJECT_ROOT / "outputs" / "power_analysis.json"
    if not path.exists():
        pytest.skip("run `make design` first")
    res = json.loads(path.read_text())["power_analysis"]
    assert load_config("sim_config")["viewers"]["n_viewers"] >= res["n_total_cuped"]
