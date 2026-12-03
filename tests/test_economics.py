import pytest

from adlift.config import load_config
from adlift.design import break_even_analysis, holdout_power
from adlift.economics import (
    ai_cost_per_1k_impressions,
    ai_cost_per_viewer,
    break_even_relative_lift,
    incremental_profit_per_viewer,
)

ACFG = load_config("analysis_config")
ECON = {
    "revenue_per_conversion": 10.0,
    "ai_cost_per_creative": 1.0,
    "impressions_per_creative": 10_000,
    "ai_serving_cost_per_1k_impressions": 0.1,
}


def test_cost_per_1k_and_viewer() -> None:
    assert ai_cost_per_1k_impressions(ECON) == pytest.approx(0.2)  # 0.1 + 1/10k*1k
    assert ai_cost_per_viewer(50, ECON) == pytest.approx(0.01)


def test_break_even_zeroes_profit() -> None:
    conv, imps = 0.025, 50
    be = break_even_relative_lift(conv, imps, ECON)
    assert be == pytest.approx(0.01 / 0.25)
    assert incremental_profit_per_viewer(be * conv, imps, ECON) == pytest.approx(0.0, abs=1e-15)


def test_min_practical_lift_exceeds_break_even() -> None:
    res = break_even_analysis(
        {"impressions_per_viewer": 34.0, "conversions_per_viewer": 0.0255}, ACFG
    )
    assert res["consistent"] and res["margin_over_break_even_pp"] > 0


def test_holdout_power_sizes() -> None:
    ho = holdout_power({"p0_primary": 0.025}, ACFG)
    h = ACFG["holdout"]
    assert ho["n_holdout"] == int(h["launch_population"] * h["share"])
    assert 0 < ho["mde_relative"] < 0.05
    assert 0 < ho["power_at_steady_state_target"] < 1
