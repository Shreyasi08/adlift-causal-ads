"""M2 experiment design: design inputs, power analysis, MDE curves and figure.

Design inputs are estimated on **untreated (control-arm) traffic only**. This stands in for
the historical data a real team would use before launching a test: the baseline rate and the
pre/post covariate relationship do not depend on treatment.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter

from adlift.economics import (
    ai_cost_per_1k_impressions,
    ai_cost_per_viewer,
    break_even_relative_lift,
)
from adlift.stats.cuped import variance_reduction
from adlift.stats.power import mde_proportions, power_proportions, sample_size_proportions
from adlift.viz.style import REFERENCE, SERIES, TEXT_SECONDARY, apply_style


def estimate_design_inputs(
    viewers: pd.DataFrame, panel: pd.DataFrame, covariates: list[str]
) -> dict[str, Any]:
    """Baseline rates and CUPED variance reduction from control-arm (untreated) viewers."""
    ctrl = viewers[viewers["treatment"] == 0]
    y = ctrl["converted"].to_numpy(float)
    x = ctrl[covariates].to_numpy(float)

    # Cumulative share of control viewers with >=1 conversion by end of week w.
    cpanel = panel[panel["viewer_id"].isin(ctrl["viewer_id"])]
    first_week = cpanel[cpanel["conversions"] > 0].groupby("viewer_id")["week"].min()
    n_weeks = int(panel["week"].max())
    cum = [float((first_week <= w).sum() / len(ctrl)) for w in range(1, n_weeks + 1)]

    per_cov = {c: variance_reduction(y, ctrl[c].to_numpy(float)) for c in covariates}
    return {
        "n_control_viewers": int(len(ctrl)),
        "p0_primary": float(y.mean()),
        "conversions_per_viewer": float(ctrl["conversions"].mean()),
        "impressions_per_viewer": float(ctrl["impressions"].mean()),
        "p0_weekly": float((cpanel["conversions"] > 0).mean()),
        "cumulative_conversion_by_week": cum,
        "cuped_covariates": covariates,
        "cuped_r2_primary": variance_reduction(y, x),
        "cuped_r2_primary_by_covariate": per_cov,
        # For contrast: CUPED on a continuous, persistent metric (organic watch time).
        "cuped_r2_organic_minutes": variance_reduction(
            ctrl["organic_minutes"].to_numpy(float), ctrl["pre_watch_minutes"].to_numpy(float)
        ),
    }


def recommended_n_total(n_total_required: float, buffer: float, round_up_to: int) -> int:
    """Required total sample size, inflated by ``buffer`` and rounded up to ``round_up_to``."""
    return int(math.ceil(n_total_required * (1 + buffer) / round_up_to) * round_up_to)


def power_analysis(inputs: dict[str, Any], acfg: dict[str, Any]) -> dict[str, Any]:
    """Sample size (unadjusted vs CUPED) for the primary metric and the recommended n."""
    alpha, power, mde = acfg["alpha"], acfg["power"], acfg["min_practical_lift_conversion"]
    two_sided = acfg["two_sided"]
    p0, r2 = inputs["p0_primary"], inputs["cuped_r2_primary"]
    kw = {"alpha": alpha, "power": power, "two_sided": two_sided}

    n_arm_unadj = math.ceil(sample_size_proportions(p0, mde, **kw))
    n_arm_cuped = math.ceil(sample_size_proportions(p0, mde, variance_reduction=r2, **kw))
    d = acfg["design"]
    n_rec = recommended_n_total(2 * n_arm_cuped, d["sample_size_buffer"], d["round_up_to"])
    n_arm_rec = n_rec / 2
    return {
        "alpha": alpha,
        "power": power,
        "two_sided": two_sided,
        "min_practical_lift": mde,
        "p0": p0,
        "absolute_mde": p0 * mde,
        "cuped_r2": r2,
        "n_per_arm_unadjusted": n_arm_unadj,
        "n_total_unadjusted": 2 * n_arm_unadj,
        "n_per_arm_cuped": n_arm_cuped,
        "n_total_cuped": 2 * n_arm_cuped,
        "cuped_sample_size_saving": 1 - n_arm_cuped / n_arm_unadj,
        "buffer": d["sample_size_buffer"],
        "n_total_recommended": n_rec,
        "mde_at_recommended_unadjusted": mde_proportions(p0, n_arm_rec, **kw),
        "mde_at_recommended_cuped": mde_proportions(p0, n_arm_rec, variance_reduction=r2, **kw),
        "power_at_recommended_cuped": power_proportions(
            p0, mde, n_arm_rec, alpha=alpha, two_sided=two_sided, variance_reduction=r2
        ),
    }


def break_even_analysis(inputs: dict[str, Any], acfg: dict[str, Any]) -> dict[str, Any]:
    """Break-even relative lift vs the minimum practical lift (are they consistent?)."""
    econ = acfg["economics"]
    imps, conv = inputs["impressions_per_viewer"], inputs["conversions_per_viewer"]
    be = break_even_relative_lift(conv, imps, econ)
    mpl = acfg["min_practical_lift_conversion"]
    return {
        "ai_cost_per_1k_impressions": ai_cost_per_1k_impressions(econ),
        "impressions_per_viewer_4wk": imps,
        "conversions_per_viewer_4wk": conv,
        "ai_cost_per_treated_viewer_4wk": ai_cost_per_viewer(imps, econ),
        "revenue_per_viewer_4wk": conv * econ["revenue_per_conversion"],
        "break_even_relative_lift": be,
        "min_practical_lift": mpl,
        "margin_over_break_even_pp": mpl - be,
        "min_practical_to_break_even_ratio": mpl / be,
        "consistent": mpl > be,
    }


def holdout_power(inputs: dict[str, Any], acfg: dict[str, Any]) -> dict[str, Any]:
    """MDE of the post-launch long-term holdout for the steady-state lift.

    The holdout keeps ``share`` of the launch population on human creatives; the
    steady-state lift is measured over a ``window_weeks`` window that starts after
    ``burn_in_weeks`` (novelty period). Baseline = 4-week conversion rate (window length 4).
    """
    h = acfg["holdout"]
    n = h["launch_population"]
    n_ctrl = n * h["share"]
    ratio = (1 - h["share"]) / h["share"]
    p0 = inputs["p0_primary"]
    kw = {"alpha": acfg["alpha"], "power": acfg["power"], "two_sided": acfg["two_sided"]}
    return {
        **h,
        "n_holdout": int(n_ctrl),
        "n_launched": int(n - n_ctrl),
        "p0_window": p0,
        "mde_relative": mde_proportions(p0, n_ctrl, ratio=ratio, **kw),
        "power_at_steady_state_target": power_proportions(
            p0, acfg["min_practical_lift_conversion"], n_ctrl, alpha=acfg["alpha"], ratio=ratio
        ),
    }


def subset_holdout_design(
    viewers: pd.DataFrame,
    panel: pd.DataFrame,
    acfg: dict[str, Any],
    column: str,
    values: list[str],
    shares: list[float],
) -> dict[str, Any]:
    """Holdout MDE for a launch limited to ``column in values``, for each holdout ``share``.

    Uses the subset's own control-arm baseline and its own break-even lift (AI cost and
    conversions per viewer). The subset's population is the platform-wide
    ``holdout.launch_population`` times the subset's share of viewers.
    """
    sub = viewers[viewers[column].astype(str).isin(values)]
    inputs = estimate_design_inputs(
        sub, panel[panel["viewer_id"].isin(sub["viewer_id"])], acfg["design"]["cuped_covariates"]
    )
    p0 = inputs["p0_primary"]
    pop_share = len(sub) / len(viewers)
    pop = acfg["holdout"]["launch_population"] * pop_share
    kw = {"alpha": acfg["alpha"], "power": acfg["power"], "two_sided": acfg["two_sided"]}
    target = acfg["min_practical_lift_conversion"]
    rows = []
    for s in shares:
        n_ctrl = pop * s
        ratio = (1 - s) / s
        rows.append(
            {
                "share": s,
                "n_holdout": int(n_ctrl),
                "n_launched": int(pop - n_ctrl),
                "mde_relative": mde_proportions(p0, n_ctrl, ratio=ratio, **kw),
                "power_at_min_practical": power_proportions(
                    p0, target, n_ctrl, alpha=acfg["alpha"], ratio=ratio
                ),
            }
        )
    return {
        "column": column,
        "values": list(values),
        "share_of_viewers": pop_share,
        "population": pop,
        "p0_window": p0,
        "break_even_lift": break_even_relative_lift(
            inputs["conversions_per_viewer"], inputs["impressions_per_viewer"], acfg["economics"]
        ),
        "target_mde": target,
        "duration_weeks": acfg["holdout"]["duration_weeks"],
        "rows": rows,
    }


def launch_holdout_design(
    viewers: pd.DataFrame, panel: pd.DataFrame, acfg: dict[str, Any]
) -> dict[str, Any]:
    """The pre-registered ``holdout.share`` applied to the devices launched in full."""
    h = acfg["holdout"]
    ls = h["launch_segment"]
    res = subset_holdout_design(viewers, panel, acfg, ls["column"], ls["values"], [h["share"]])
    return {**res, **res.pop("rows")[0]}


def segment_gate_design(
    viewers: pd.DataFrame, panel: pd.DataFrame, acfg: dict[str, Any]
) -> dict[str, Any]:
    """Size a larger holdout for a device whose own A/B evidence is inconclusive.

    The device launches to ``1 - share`` of its viewers. Pre-registered rule: pick the
    smallest candidate share whose MDE is at or below the minimum practical lift (or the
    largest candidate if none is).
    """
    g = acfg["holdout"]["segment_gate"]
    res = subset_holdout_design(
        viewers, panel, acfg, g["column"], [g["value"]], g["candidate_shares"]
    )
    ok = [r for r in res["rows"] if r["mde_relative"] <= res["target_mde"]]
    chosen = min(ok, key=lambda r: r["share"]) if ok else max(res["rows"], key=lambda r: r["share"])
    return {**res, "chosen": chosen, "chosen_meets_target": bool(ok)}


def mde_curve(p0: float, r2: float, acfg: dict[str, Any], n_points: int = 60) -> pd.DataFrame:
    """Relative MDE vs total sample size (50/50 split), unadjusted and with CUPED."""
    lo, hi = acfg["design"]["mde_curve_n_total"]
    kw = {"alpha": acfg["alpha"], "power": acfg["power"], "two_sided": acfg["two_sided"]}
    n_total = np.geomspace(lo, hi, n_points)
    return pd.DataFrame(
        {
            "n_total": n_total,
            "mde_unadjusted": [mde_proportions(p0, n / 2, **kw) for n in n_total],
            "mde_cuped": [mde_proportions(p0, n / 2, variance_reduction=r2, **kw) for n in n_total],
        }
    )


def extend_cumulative_rates(cum: list[float], max_weeks: int) -> tuple[np.ndarray, np.ndarray]:
    """Extrapolate cumulative conversion beyond observed weeks with the last weekly hazard.

    Returns (rates for weeks 1..max_weeks, boolean mask of extrapolated weeks).
    """
    surv = 1 - np.asarray(cum)
    hazard_ratio = surv[-1] / surv[-2]
    weeks = np.arange(1, max_weeks + 1)
    extra = surv[-1] * hazard_ratio ** (weeks[len(cum) :] - len(cum))
    rates = 1 - np.concatenate([surv, extra])
    return rates, weeks > len(cum)


def mde_by_duration(
    cum: list[float], r2: float, n_total: int, acfg: dict[str, Any]
) -> pd.DataFrame:
    """Relative MDE at fixed ``n_total`` for test durations of 1..max_duration_weeks.

    Assumes a fixed cohort of viewers (all enrolled at start) and the same CUPED R^2 at
    every duration.
    """
    rates, extrapolated = extend_cumulative_rates(cum, acfg["design"]["max_duration_weeks"])
    kw = {"alpha": acfg["alpha"], "power": acfg["power"], "two_sided": acfg["two_sided"]}
    return pd.DataFrame(
        {
            "weeks": np.arange(1, len(rates) + 1),
            "p0": rates,
            "extrapolated": extrapolated,
            "mde_unadjusted": [mde_proportions(p, n_total / 2, **kw) for p in rates],
            "mde_cuped": [
                mde_proportions(p, n_total / 2, variance_reduction=r2, **kw) for p in rates
            ],
        }
    )


def plot_power_analysis(curve: pd.DataFrame, duration: pd.DataFrame, res: dict[str, Any]) -> Figure:
    """Two panels: MDE vs sample size, and MDE vs test duration at the recommended n."""
    import matplotlib.pyplot as plt

    apply_style()
    target = res["min_practical_lift"] * 100
    n_rec_m = res["n_total_recommended"] / 1e6
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))

    x = curve["n_total"] / 1e6
    a.plot(x, curve["mde_unadjusted"] * 100, color=SERIES[0], label="Unadjusted")
    a.plot(
        x,
        curve["mde_cuped"] * 100,
        color=SERIES[1],
        ls="--",
        label=f"CUPED (R² = {res['cuped_r2']:.2%})",
    )
    a.axhline(target, color=REFERENCE, lw=1, ls=":")
    a.axvline(n_rec_m, color=REFERENCE, lw=1, ls=":")
    a.annotate(
        f"+{target:.0f}% minimum practical lift",
        (x.iloc[0], target),
        xytext=(2, 4),
        textcoords="offset points",
        fontsize=8,
        color=TEXT_SECONDARY,
    )
    a.set_xscale("log")
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xticks([0.25, 0.5, 1, 2, 4, 8], labels=["0.25", "0.5", "1", "2", "4", "8"])
    a.annotate(
        f"recommended n = {n_rec_m:.1f}M",
        (n_rec_m, curve["mde_unadjusted"].max() * 100),
        xytext=(4, -10),
        textcoords="offset points",
        fontsize=8,
        color=TEXT_SECONDARY,
    )
    a.set_xlabel("Total viewers in test (millions, log scale)")
    a.set_ylabel("Minimum detectable relative lift (%)")
    a.set_title(
        f"{n_rec_m:.1f}M viewers for +{target:.0f}%; CUPED lines overlap (saves "
        f"{res['cuped_sample_size_saving']:.1%})"
    )
    a.legend(loc="lower left")

    obs, ext = duration[~duration["extrapolated"]], duration[duration["extrapolated"]]
    b.plot(
        obs["weeks"], obs["mde_cuped"] * 100, color=SERIES[0], marker="o", label="Observed baseline"
    )
    joined = pd.concat([obs.tail(1), ext])
    b.plot(
        joined["weeks"],
        joined["mde_cuped"] * 100,
        color=SERIES[0],
        marker="o",
        ls="--",
        mfc="white",
        label="Extrapolated baseline",
    )
    b.axhline(target, color=REFERENCE, lw=1, ls=":")
    b.set_xticks(duration["weeks"])
    b.set_xlabel("Test duration (weeks)")
    b.set_ylabel("Minimum detectable relative lift (%)")
    b.set_title(f"At {n_rec_m:.1f}M viewers, 4 weeks is needed to reach +{target:.0f}%")
    b.legend(loc="upper right")
    b.set_ylim(bottom=0)

    fig.suptitle(
        "Power analysis: primary metric = 4-week viewer conversion rate "
        f"(baseline {res['p0']:.2%}, α = {res['alpha']}, two-sided)",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    return fig
