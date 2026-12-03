"""AutoCreative unit economics: AI cost, break-even lift, incremental profit (illustrative)."""

from __future__ import annotations

from typing import Any


def ai_cost_per_1k_impressions(econ: dict[str, Any]) -> float:
    """Serving cost plus generation cost amortised over impressions per creative (USD / 1k)."""
    generation = econ["ai_cost_per_creative"] / econ["impressions_per_creative"] * 1000
    return float(econ["ai_serving_cost_per_1k_impressions"] + generation)


def ai_cost_per_viewer(impressions_per_viewer: float, econ: dict[str, Any]) -> float:
    """AI cost (USD) of serving ``impressions_per_viewer`` AI impressions to one viewer."""
    return float(impressions_per_viewer * ai_cost_per_1k_impressions(econ) / 1000)


def break_even_relative_lift(
    conversions_per_viewer: float, impressions_per_viewer: float, econ: dict[str, Any]
) -> float:
    """Relative lift in conversions per viewer at which incremental revenue equals AI cost.

    Revenue per treated viewer = lift * conversions_per_viewer * revenue_per_conversion;
    cost per treated viewer = impressions_per_viewer * cost_per_1k / 1000.
    """
    revenue_at_baseline = conversions_per_viewer * econ["revenue_per_conversion"]
    return ai_cost_per_viewer(impressions_per_viewer, econ) / revenue_at_baseline


def incremental_profit_per_viewer(
    delta_conversions_per_viewer: float, impressions_per_viewer: float, econ: dict[str, Any]
) -> float:
    """Incremental profit (USD) per treated viewer: incremental revenue minus AI cost."""
    revenue = delta_conversions_per_viewer * econ["revenue_per_conversion"]
    return float(revenue - ai_cost_per_viewer(impressions_per_viewer, econ))
