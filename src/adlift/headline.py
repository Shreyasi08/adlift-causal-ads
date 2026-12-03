"""Headline numbers: one registry that feeds the memo, the README and ``headline_numbers.md``.

Each number is declared once, with its source file in ``outputs/`` and the field path inside it.
Reports never type a result by hand: they render ``{{key}}`` placeholders from :func:`collect`.

Field paths use dots for dict keys and ``[k=v]`` (or ``[k=v,k2=v2]``) to pick the one list
element whose fields match, e.g. ``guardrails.rows[guardrail=skip_rate].estimate``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adlift.data.io import OUTPUTS_DIR

_TOKEN = re.compile(r"([^.\[\]]+)|\[([^\]]+)\]")

# basis labels: how a number was obtained (matters when quoting it)
EST = "estimate (A/B data)"
TRUTH = "simulated truth (validation only)"
REAL = "real data (Criteo)"


@dataclass(frozen=True)
class Number:
    """One headline number: where it lives and how to print it."""

    key: str
    label: str
    source: str  # file stem in outputs/, or "derived"
    path: str  # field path, or the formula for derived numbers
    fmt: str
    section: str
    basis: str = EST
    fn: Callable[[dict[str, float]], float] | None = None  # derived numbers only


def resolve(obj: Any, path: str) -> Any:
    """Follow a field path (see module docstring) into nested dicts/lists."""
    for key, sel in _TOKEN.findall(path):
        if key:
            obj = obj[key]
            continue
        if sel.lstrip("-").isdigit():
            obj = obj[int(sel)]
            continue
        conds = [c.split("=", 1) for c in sel.split(",")]
        hits = [e for e in obj if all(str(e.get(k)) == v for k, v in conds)]
        if len(hits) != 1:
            raise KeyError(f"selector [{sel}] matched {len(hits)} elements in {path!r}")
        obj = hits[0]
    return obj


def _signed(s: str, x: float) -> str:
    return ("+" if x > 0 else "") + s


def fmt_value(x: Any, fmt: str) -> str:
    """Format a raw value. Percent formats multiply by 100; ``usdm`` is per-viewer -> per 1M."""
    if fmt == "int":
        return f"{int(round(x)):,}"
    if fmt == "str":
        return str(x)
    if fmt.startswith("spct") or fmt.startswith("pct"):
        nd = int(fmt[-1])
        s = f"{x * 100:.{nd}f}%".replace("-", "−")
        return _signed(s, x) if fmt.startswith("s") else s
    if fmt.startswith("rawpp"):  # value already in percentage points
        return f"{x:.{int(fmt[-1])}f} pp"
    if fmt.startswith("spp") or fmt.startswith("pp"):
        nd = int(fmt[-1])
        s = f"{x * 100:.{nd}f} pp".replace("-", "−")
        return _signed(s, x) if fmt.startswith("s") else s
    if fmt in ("usd", "usdm"):
        v = x * 1e6 if fmt == "usdm" else x
        return ("−" if v < 0 else "") + f"${abs(v):,.0f}"
    if fmt.startswith("share"):
        nd = int(fmt[-1]) if fmt[-1].isdigit() else 0
        return f"{x * 100:.{nd}f}%"
    if fmt.startswith("x"):
        return f"{x:.{int(fmt[-1])}f}×"
    if fmt.startswith("f"):
        return f"{x:.{int(fmt[-1])}f}".replace("-", "−")
    if fmt == "e4":  # Qini coefficients
        return f"{x * 1e4:.2f}e-4".replace("-", "−", 1) if x < 0 else f"{x * 1e4:.2f}e-4"
    raise ValueError(f"unknown format {fmt!r}")


def _n(key, label, source, path, fmt, section, basis=EST) -> Number:  # noqa: ANN001
    return Number(key, label, source, path, fmt, section, basis)


def _d(key, label, formula, fn, fmt, section, basis=EST) -> Number:  # noqa: ANN001
    return Number(key, label, "derived", formula, fmt, section, basis, fn)


VAB, NOV, UPL, POW = "viewer_ab_results", "novelty_results", "uplift_results", "power_analysis"
_GR = "guardrails.rows[guardrail={}]"
_SG = "segment_guardrails.rows[guardrail={},device={}]"
_SEG = "segments.rows[metric=converted,value={}]"
_SIMP = "simulated.truth.policy_rows[kind={}].true_profit_per_viewer"
_CRI = "criteo.exposure.outcomes.{}"
_LS = "lambda_sensitivity_summary"

S6 = "Desktop gate (holdout design for the inconclusive segment)"
S1, S2, S3, S4, S5 = (
    "Experiment design (M2)",
    "Viewer A/B test (M3)",
    "Novelty & fatigue (M4)",
    "Uplift on simulated data (M5a)",
    "Uplift on Criteo (M5b)",
)

SPEC: list[Number] = [
    # ---- M2 design
    _n("n_viewers", "Viewers in the simulated A/B test", VAB, "n_viewers", "int", S1),
    _n(
        "design_mde",
        "Design MDE (relative, CUPED, 80% power)",
        POW,
        "power_analysis.mde_at_recommended_cuped",
        "pct2",
        S1,
    ),
    _n("holdout_share", "Long-term holdout share", POW, "long_term_holdout.share", "share0", S1),
    _n(
        "holdout_weeks",
        "Long-term holdout duration (weeks)",
        POW,
        "long_term_holdout.duration_weeks",
        "int",
        S1,
    ),
    _n(
        "holdout_mde",
        "Mobile holdout MDE on steady-state lift (relative)",
        POW,
        "launch_holdout.mde_relative",
        "pct2",
        S1,
    ),
    _n(
        "holdout_power",
        "Mobile holdout power at the minimum practical lift",
        POW,
        "launch_holdout.power_at_min_practical",
        "share0",
        S1,
    ),
    _n(
        "gate_share",
        "Desktop holdout share (smallest with MDE ≤ min practical lift)",
        POW,
        "segment_gate.chosen.share",
        "share0",
        S6,
    ),
    _n(
        "gate_mde",
        "Desktop holdout MDE at the chosen share",
        POW,
        "segment_gate.chosen.mde_relative",
        "pct2",
        S6,
    ),
    _n(
        "gate_mde_20",
        "Desktop holdout MDE at a 20% share",
        POW,
        "segment_gate.rows[share=0.2].mde_relative",
        "pct2",
        S6,
    ),
    _n(
        "gate_power",
        "Desktop holdout power at the minimum practical lift",
        POW,
        "segment_gate.chosen.power_at_min_practical",
        "share0",
        S6,
    ),
    _n(
        "gate_n_holdout",
        "Desktop holdout size (illustrative 20M-viewer platform)",
        POW,
        "segment_gate.chosen.n_holdout",
        "int",
        S6,
    ),
    _n(
        "desk_be",
        "Desktop break-even lift (own AI cost and conversion rate)",
        POW,
        "segment_gate.break_even_lift",
        "pct2",
        S6,
    ),
    _n(
        "desk_share", "Desktop share of viewers", POW, "segment_gate.share_of_viewers", "share0", S6
    ),
    # ---- M3 viewer A/B
    _n("srm_p", "SRM chi-square p-value", VAB, "srm.overall.p_value", "f2", S2),
    _n("control_rate", "Control 4-week conversion rate", VAB, "primary.control_mean", "pct2", S2),
    _n(
        "lift",
        "Primary 4-week conversion lift (CUPED, relative)",
        VAB,
        "primary.rel_effect",
        "spct2",
        S2,
    ),
    _n("lift_lo", "Primary lift, 95% CI low", VAB, "primary.rel_ci_low", "pct2", S2),
    _n("lift_hi", "Primary lift, 95% CI high", VAB, "primary.rel_ci_high", "pct2", S2),
    _n("lift_abs", "Primary lift (absolute)", VAB, "primary.abs_effect", "spp3", S2),
    _n(
        "break_even",
        "Break-even relative lift (after AI cost)",
        VAB,
        "practical_significance.break_even_lift",
        "pct2",
        S2,
    ),
    _n(
        "min_practical",
        "Minimum practical lift",
        VAB,
        "practical_significance.min_practical_lift",
        "pct0",
        S2,
    ),
    _n(
        "profit_4wk",
        "4-week incremental profit per 1M treated viewers",
        VAB,
        "practical_significance.incremental_profit_per_1m_viewers_usd.estimate",
        "usd",
        S2,
    ),
    _n(
        "profit_4wk_lo",
        "4-week profit per 1M, 95% CI low",
        VAB,
        "practical_significance.incremental_profit_per_1m_viewers_usd.ci_low",
        "usd",
        S2,
    ),
    _n(
        "profit_4wk_hi",
        "4-week profit per 1M, 95% CI high",
        VAB,
        "practical_significance.incremental_profit_per_1m_viewers_usd.ci_high",
        "usd",
        S2,
    ),
    _d(
        "incr_conv_per_1m",
        "Incremental conversions per 1M treated viewers (4 weeks)",
        "viewer_ab_results: practical_significance.conversions_per_viewer.abs_effect × 1e6",
        lambda r: r["_conv_abs"] * 1e6,
        "int",
        S2,
    ),
    _n(
        "_conv_abs",
        "Incremental conversions per treated viewer",
        VAB,
        "practical_significance.conversions_per_viewer.abs_effect",
        "f5",
        S2,
    ),
    _n(
        "cuped_vr_organic",
        "CUPED variance reduction, organic watch minutes",
        VAB,
        "variance_reduction.organic_minutes[method=cuped_pre_watch_minutes].variance_reduction",
        "share0",
        S2,
    ),
    _n(
        "cuped_vr_conv",
        "CUPED variance reduction, conversion (weak pre-period signal)",
        VAB,
        "variance_reduction.converted[method=cuped_pre_converted].variance_reduction",
        "share2",
        S2,
    ),
    _n(
        "cov_conv",
        "95% CI coverage, conversion lift (200 sims)",
        VAB,
        "coverage.summary[metric=conversion_rate,method=unadjusted (Welch)].coverage",
        "share1",
        S2,
        TRUTH,
    ),
    _n(
        "cov_skip_delta",
        "95% CI coverage, skip rate, delta method",
        VAB,
        "coverage.summary[metric=skip_rate,method=delta method].coverage",
        "share1",
        S2,
        TRUTH,
    ),
    _n(
        "cov_skip_naive",
        "95% CI coverage, skip rate, naive iid SE",
        VAB,
        "coverage.summary[metric=skip_rate,method=naive iid-impression SE].coverage",
        "share1",
        S2,
        TRUTH,
    ),
    _n(
        "gr_skip",
        "Skip rate change (overall)",
        VAB,
        _GR.format("skip_rate") + ".estimate",
        "spp2",
        S2,
    ),
    _n(
        "gr_organic",
        "Organic watch minutes change (overall)",
        VAB,
        _GR.format("organic_watch_minutes") + ".estimate",
        "spct2",
        S2,
    ),
    _n(
        "gr_negfb",
        "Negative feedback change (overall)",
        VAB,
        _GR.format("negative_feedback_per_1k") + ".estimate",
        "spct2",
        S2,
    ),
    _n(
        "gr_negfb_lo",
        "Negative feedback, 95% CI low",
        VAB,
        _GR.format("negative_feedback_per_1k") + ".ci_low",
        "pct2",
        S2,
    ),
    _n(
        "gr_negfb_hi",
        "Negative feedback, 95% CI high",
        VAB,
        _GR.format("negative_feedback_per_1k") + ".ci_high",
        "pct2",
        S2,
    ),
    _n(
        "gr_negfb_thr",
        "Negative feedback threshold",
        VAB,
        _GR.format("negative_feedback_per_1k") + ".threshold",
        "pct0",
        S2,
    ),
    _n(
        "ctv_skip",
        "CTV skip rate change",
        VAB,
        _SG.format("skip_rate", "ctv") + ".estimate",
        "spp2",
        S2,
    ),
    _n(
        "ctv_skip_lo",
        "CTV skip rate, 95% CI low",
        VAB,
        _SG.format("skip_rate", "ctv") + ".ci_low",
        "pp2",
        S2,
    ),
    _n(
        "ctv_skip_hi",
        "CTV skip rate, 95% CI high",
        VAB,
        _SG.format("skip_rate", "ctv") + ".ci_high",
        "pp2",
        S2,
    ),
    _n("skip_thr", "Skip rate threshold", VAB, _GR.format("skip_rate") + ".threshold", "pp0", S2),
    _n(
        "desk_negfb",
        "Desktop negative feedback change",
        VAB,
        _SG.format("negative_feedback_per_1k", "desktop") + ".estimate",
        "spct1",
        S2,
    ),
    _n(
        "desk_negfb_lo",
        "Desktop negative feedback, 95% CI low",
        VAB,
        _SG.format("negative_feedback_per_1k", "desktop") + ".ci_low",
        "pct1",
        S2,
    ),
    _n(
        "desk_negfb_hi",
        "Desktop negative feedback, 95% CI high",
        VAB,
        _SG.format("negative_feedback_per_1k", "desktop") + ".ci_high",
        "pct1",
        S2,
    ),
    _n(
        "mob_negfb",
        "Mobile negative feedback change",
        VAB,
        _SG.format("negative_feedback_per_1k", "mobile") + ".estimate",
        "spct1",
        S2,
    ),
    _n(
        "mob_negfb_hi",
        "Mobile negative feedback, 95% CI high",
        VAB,
        _SG.format("negative_feedback_per_1k", "mobile") + ".ci_high",
        "pct1",
        S2,
    ),
    _n(
        "mobile_lift", "Mobile 4-week lift", VAB, _SEG.format("mobile") + ".rel_effect", "spct1", S2
    ),
    _n(
        "mobile_lift_lo",
        "Mobile lift, 95% CI low",
        VAB,
        _SEG.format("mobile") + ".rel_ci_low",
        "pct1",
        S2,
    ),
    _n(
        "mobile_lift_hi",
        "Mobile lift, 95% CI high",
        VAB,
        _SEG.format("mobile") + ".rel_ci_high",
        "pct1",
        S2,
    ),
    _n(
        "desk_lift", "Desktop 4-week lift", VAB, _SEG.format("desktop") + ".rel_effect", "spct1", S2
    ),
    _n(
        "desk_lift_lo",
        "Desktop lift, 95% CI low",
        VAB,
        _SEG.format("desktop") + ".rel_ci_low",
        "pct1",
        S2,
    ),
    _n(
        "desk_lift_hi",
        "Desktop lift, 95% CI high",
        VAB,
        _SEG.format("desktop") + ".rel_ci_high",
        "pct1",
        S2,
    ),
    # ---- M4 novelty
    _n("wk1_lift", "Week-1 lift", NOV, "overall.weekly[week=1].rel_effect", "spct1", S3),
    _n("wk4_lift", "Week-4 lift", NOV, "overall.weekly[week=4].rel_effect", "spct1", S3),
    _n("naive", "Naive 4-week lift (Welch)", NOV, "naive_4wk.rel_effect", "spct2", S3),
    _n(
        "fitted_lambda",
        "Fitted decay rate λ (free fit, per week)",
        NOV,
        "overall.fit.lambda",
        "f2",
        S3,
    ),
    _n(
        "tau_free",
        "Fitted steady-state lift τ∞ (free fit)",
        NOV,
        "comparison[target_estimand=steady_state].value",
        "spct2",
        S3,
    ),
    _n(
        "tau_free_lo",
        "τ∞ free fit, bootstrap 95% CI low",
        NOV,
        "comparison[target_estimand=steady_state].ci_low",
        "pct1",
        S3,
    ),
    _n(
        "tau_free_hi",
        "τ∞ free fit, bootstrap 95% CI high",
        NOV,
        "comparison[target_estimand=steady_state].ci_high",
        "pct1",
        S3,
    ),
    _n(
        "share_at_bound",
        "Free-fit bootstrap replicates ending at a parameter bound",
        NOV,
        "decision.share_replicates_at_bound",
        "share0",
        S3,
    ),
    _n(
        "tau_min", "Pooled τ∞, min over λ ∈ [0.3, 3]", NOV, f"overall.{_LS}.tau_inf_min", "pct2", S3
    ),
    _n(
        "tau_max", "Pooled τ∞, max over λ ∈ [0.3, 3]", NOV, f"overall.{_LS}.tau_inf_max", "pct2", S3
    ),
    _n(
        "tau_ci_low_min",
        "Pooled τ∞, lowest 95% CI bound over λ",
        NOV,
        f"overall.{_LS}.ci_low_min",
        "pct1",
        S3,
    ),
    _n(
        "tau_ci_high_max",
        "Pooled τ∞, highest 95% CI bound over λ",
        NOV,
        f"overall.{_LS}.ci_high_max",
        "pct1",
        S3,
    ),
    _n(
        "ss_profit_min",
        "Pooled steady-state profit per 1M viewers (4 wk), min over λ",
        NOV,
        "steady_state_profit.profit_min",
        "usd",
        S3,
    ),
    _n(
        "ss_profit_max",
        "Pooled steady-state profit per 1M viewers (4 wk), max over λ",
        NOV,
        "steady_state_profit.profit_max",
        "usd",
        S3,
    ),
    _n(
        "lp_tau_ci_high_max",
        "Mobile τ∞, highest 95% CI bound over λ",
        NOV,
        f"launch_population.{_LS}.ci_high_max",
        "pct1",
        S3,
    ),
    _n(
        "lp_share",
        "Mobile (full-launch population) share of viewers",
        NOV,
        "launch_population.share_of_viewers",
        "share0",
        S3,
    ),
    _n(
        "lp_break_even",
        "Mobile break-even lift",
        NOV,
        "launch_population.break_even_lift",
        "pct2",
        S3,
    ),
    _n(
        "lp_naive",
        "Mobile naive 4-week lift",
        NOV,
        "launch_population.naive_4wk.rel_effect",
        "spct2",
        S3,
    ),
    _n(
        "lp_tau_min",
        "Mobile τ∞, min over λ ∈ [0.3, 3]",
        NOV,
        f"launch_population.{_LS}.tau_inf_min",
        "pct2",
        S3,
    ),
    _n(
        "lp_tau_max",
        "Mobile τ∞, max over λ ∈ [0.3, 3]",
        NOV,
        f"launch_population.{_LS}.tau_inf_max",
        "pct2",
        S3,
    ),
    _n(
        "lp_ci_low_min",
        "Mobile τ∞, lowest 95% CI bound over λ",
        NOV,
        f"launch_population.{_LS}.ci_low_min",
        "pct1",
        S3,
    ),
    _n(
        "lp_profit_min",
        "Steady-state profit per 1M mobile viewers (4 wk), min over λ",
        NOV,
        "launch_population.steady_state_profit.profit_min",
        "usd",
        S3,
    ),
    _n(
        "lp_profit_max",
        "Steady-state profit per 1M mobile viewers (4 wk), max over λ",
        NOV,
        "launch_population.steady_state_profit.profit_max",
        "usd",
        S3,
    ),
    _n(
        "lp_profit_lo",
        "Steady-state profit per 1M mobile viewers, lowest CI bound",
        NOV,
        "launch_population.steady_state_profit.profit_ci_low_min",
        "usd",
        S3,
    ),
    _n(
        "lp_profit_hi",
        "Steady-state profit per 1M mobile viewers, highest CI bound",
        NOV,
        "launch_population.steady_state_profit.profit_ci_high_max",
        "usd",
        S3,
    ),
    _n("ctv_tau_min", "CTV τ∞, min over λ", NOV, f"segments.ctv.{_LS}.tau_inf_min", "spct1", S3),
    _n("ctv_tau_max", "CTV τ∞, max over λ", NOV, f"segments.ctv.{_LS}.tau_inf_max", "spct1", S3),
    _n(
        "ctv_tau",
        "CTV τ∞ at the pooled λ",
        NOV,
        "segments.ctv.fixed_lambda_fit.tau_inf",
        "spct1",
        S3,
    ),
    _n(
        "ctv_tau_lo",
        "CTV τ∞ at pooled λ, 95% CI low",
        NOV,
        "segments.ctv.fixed_lambda_fit.tau_inf_ci.ci_low",
        "pct1",
        S3,
    ),
    _n(
        "ctv_tau_hi",
        "CTV τ∞ at pooled λ, 95% CI high",
        NOV,
        "segments.ctv.fixed_lambda_fit.tau_inf_ci.ci_high",
        "pct1",
        S3,
    ),
    _n(
        "ctv_p_be",
        "CTV P(τ∞ > break-even) at pooled λ",
        NOV,
        "segments.ctv.fixed_lambda_fit.p_tau_inf_gt.break_even",
        "f2",
        S3,
    ),
    _n(
        "ho_halfwidth",
        "Mobile holdout expected 95% CI half-width on τ∞",
        NOV,
        "launch_population.holdout.holdout_expected_ci_half_width",
        "pp2",
        S3,
    ),
    _n(
        "cur_width",
        "Mobile τ∞ bootstrap CI width (current, free fit)",
        NOV,
        "launch_population.holdout.current_tau_inf_ci_width",
        "pp1",
        S3,
    ),
    _n(
        "ho_gain",
        "Mobile holdout precision gain vs current fit",
        NOV,
        "launch_population.holdout.precision_gain_factor",
        "x0",
        S3,
    ),
    _d(
        "overstate_est_min",
        "Naive lift vs τ∞ over λ range: smallest overstatement",
        "novelty_results: naive_4wk.rel_effect / overall."
        "lambda_sensitivity_summary.tau_inf_max − 1",
        lambda r: r["naive"] / r["tau_max"] - 1,
        "share0",
        S3,
    ),
    _d(
        "overstate_est_max",
        "Naive lift vs τ∞ over λ range: largest overstatement",
        "novelty_results: naive_4wk.rel_effect / overall."
        "lambda_sensitivity_summary.tau_inf_min − 1",
        lambda r: r["naive"] / r["tau_min"] - 1,
        "share0",
        S3,
    ),
    _n("true_ss", "True steady-state lift", NOV, "truth.overall.steady_state", "pct2", S3, TRUTH),
    _n("wk4_true", "True week-4 lift", NOV, "truth_check.weekly[week=4].truth", "pct1", S3, TRUTH),
    _n(
        "wk4_z",
        "Week-4 estimate vs its truth (z-score)",
        NOV,
        "truth_check.weekly[week=4].z",
        "f1",
        S3,
        TRUTH,
    ),
    _n("true_4wk", "True 4-week lift", NOV, "truth.overall.total_4wk", "pct2", S3, TRUTH),
    _n(
        "true_lambda",
        "True decay rate λ",
        NOV,
        "truth_check.lambda.true_lambda.anchored",
        "f2",
        S3,
        TRUTH,
    ),
    _n(
        "overstate_pp",
        "Naive lift minus true steady state",
        NOV,
        "truth_check.naive_overstatement_vs_truth_pp",
        "rawpp2",
        S3,
        TRUTH,
    ),
    _n(
        "overstate_rel",
        "Naive lift overstates true steady state by",
        NOV,
        "truth_check.naive_overstatement_vs_truth_rel",
        "share0",
        S3,
        TRUTH,
    ),
    _n(
        "ctv_true_ss",
        "True CTV steady-state lift",
        NOV,
        "truth.segments.ctv.steady_state",
        "spct2",
        S3,
        TRUTH,
    ),
    # ---- M5a simulated uplift
    _n(
        "sim_n_train",
        "Uplift training set size (validation and test: 1M each)",
        UPL,
        "simulated.n_train",
        "int",
        S4,
    ),
    _n("qini_s", "S-learner test Qini", UPL, "simulated.models.s.qini_coefficient", "e4", S4),
    _n(
        "qini_s_lo",
        "S-learner test Qini, 95% CI low",
        UPL,
        "simulated.models.s.qini_ci.ci_low",
        "e4",
        S4,
    ),
    _n(
        "qini_s_hi",
        "S-learner test Qini, 95% CI high",
        UPL,
        "simulated.models.s.qini_ci.ci_high",
        "e4",
        S4,
    ),
    _n("qini_t", "T-learner test Qini", UPL, "simulated.models.t.qini_coefficient", "e4", S4),
    _n("qini_x", "X-learner test Qini", UPL, "simulated.models.x.qini_coefficient", "e4", S4),
    _n(
        "qini_cf",
        "Causal forest test Qini",
        UPL,
        "simulated.models.causal_forest.qini_coefficient",
        "e4",
        S4,
    ),
    _n(
        "qini_rand_lo",
        "Random-score Qini band, low",
        UPL,
        "simulated.random.qini_ci.ci_low",
        "e4",
        S4,
    ),
    _n(
        "qini_rand_hi",
        "Random-score Qini band, high",
        UPL,
        "simulated.random.qini_ci.ci_high",
        "e4",
        S4,
    ),
    _n(
        "qini_oracle",
        "Oracle (true τ) Qini",
        UPL,
        "simulated.truth.oracle_qini_coefficient",
        "e4",
        S4,
        TRUTH,
    ),
    _n(
        "spearman_s",
        "S-learner Spearman(τ̂, τ)",
        UPL,
        "simulated.truth.models.s.spearman",
        "f2",
        S4,
        TRUTH,
    ),
    _n(
        "spearman_t",
        "T-learner Spearman(τ̂, τ)",
        UPL,
        "simulated.truth.models.t.spearman",
        "f2",
        S4,
        TRUTH,
    ),
    _n(
        "spearman_x",
        "X-learner Spearman(τ̂, τ)",
        UPL,
        "simulated.truth.models.x.spearman",
        "f2",
        S4,
        TRUTH,
    ),
    _n(
        "spearman_cf",
        "Causal forest Spearman(τ̂, τ)",
        UPL,
        "simulated.truth.models.causal_forest.spearman",
        "f2",
        S4,
        TRUTH,
    ),
    _n(
        "frac_val",
        "Top-k fraction chosen on validation",
        UPL,
        "simulated.policy.best_fraction_validation",
        "share0",
        S4,
    ),
    _n(
        "frac_test",
        "Top-k fraction chosen on test (cautionary)",
        UPL,
        "simulated.policy.best_fraction_test_cautionary",
        "share0",
        S4,
    ),
    _n(
        "pp_treat_all",
        "True profit per 1M viewers: treat all",
        UPL,
        "simulated.truth.policy_rows[policy=treat all].true_profit_per_viewer",
        "usdm",
        S4,
        TRUTH,
    ),
    _n(
        "pp_rule",
        "True profit per 1M viewers: all except CTV",
        UPL,
        _SIMP.format("rule"),
        "usdm",
        S4,
        TRUTH,
    ),
    _n(
        "pp_ml_thr",
        "True profit per 1M viewers: ML threshold",
        UPL,
        _SIMP.format("model_threshold"),
        "usdm",
        S4,
        TRUTH,
    ),
    _n(
        "pp_ml_val",
        "True profit per 1M viewers: ML top-k (validation)",
        UPL,
        _SIMP.format("model_top_validation"),
        "usdm",
        S4,
        TRUTH,
    ),
    _n(
        "pp_ml_caut",
        "True profit per 1M viewers: ML top-k chosen on test",
        UPL,
        _SIMP.format("model_top_test_cautionary"),
        "usdm",
        S4,
        TRUTH,
    ),
    _n(
        "pp_ml_caut_est",
        "Estimated profit per 1M viewers: ML top-k chosen on test",
        UPL,
        "simulated.policy.rows[kind=model_top_test_cautionary].profit_per_viewer",
        "usdm",
        S4,
    ),
    _n(
        "pp_oracle",
        "True profit per 1M viewers: oracle",
        UPL,
        _SIMP.format("oracle"),
        "usdm",
        S4,
        TRUTH,
    ),
    _n(
        "pp_se",
        "Estimated SE of one policy's profit per 1M viewers (treat all)",
        UPL,
        "simulated.policy.rows[policy=treat all].se",
        "usdm",
        S4,
    ),
    _n(
        "rule_share",
        "Rule share of oracle profit",
        UPL,
        "summary.simulated.rule_share_of_oracle",
        "share0",
        S4,
        TRUTH,
    ),
    _n(
        "treat_all_share",
        "Treat-all share of oracle profit",
        UPL,
        "summary.simulated.treat_all_share_of_oracle",
        "share0",
        S4,
        TRUTH,
    ),
    _n(
        "ml_share",
        "ML top-k (validation) share of oracle profit",
        UPL,
        "summary.simulated.ml_validation_share_of_oracle",
        "share0",
        S4,
        TRUTH,
    ),
    _n(
        "ml_thr_share",
        "ML threshold share of oracle profit",
        UPL,
        "summary.simulated.ml_threshold_share_of_oracle",
        "share0",
        S4,
        TRUTH,
    ),
    _d(
        "rule_vs_all",
        "Rule profit gain over treat-all (true)",
        "uplift_results: policy_rows rule / treat all − 1",
        lambda r: r["pp_rule"] / r["pp_treat_all"] - 1,
        "share1",
        S4,
        TRUTH,
    ),
    _n(
        "sim_u10_over_ate",
        "Simulated uplift@10% / ATE (best learner)",
        UPL,
        "summary.simulated.uplift_at_10_over_ate",
        "x1",
        S4,
    ),
    # ---- M5b Criteo
    _n("cri_rows", "Criteo rows", UPL, "criteo.n_rows", "int", S5, REAL),
    _n(
        "cri_treated",
        "Criteo share treated",
        UPL,
        "criteo.exposure.share_treated",
        "share0",
        S5,
        REAL,
    ),
    _n(
        "cri_p_exp",
        "Criteo P(exposed given treated)",
        UPL,
        "criteo.exposure.p_exposed_given_treated",
        "share1",
        S5,
        REAL,
    ),
    _n(
        "cri_visit_itt",
        "Criteo visit ITT (absolute)",
        UPL,
        _CRI.format("visit") + ".itt_abs",
        "spp2",
        S5,
        REAL,
    ),
    _n(
        "cri_visit_itt_lo",
        "Criteo visit ITT, 95% CI low",
        UPL,
        _CRI.format("visit") + ".itt_ci[0]",
        "pp2",
        S5,
        REAL,
    ),
    _n(
        "cri_visit_itt_hi",
        "Criteo visit ITT, 95% CI high",
        UPL,
        _CRI.format("visit") + ".itt_ci[1]",
        "pp2",
        S5,
        REAL,
    ),
    _n(
        "cri_visit_rel",
        "Criteo visit ITT (relative)",
        UPL,
        _CRI.format("visit") + ".itt_rel",
        "spct0",
        S5,
        REAL,
    ),
    _n(
        "cri_visit_iv",
        "Criteo visit effect on the exposed (IV/Wald)",
        UPL,
        _CRI.format("visit") + ".exposed_effect_iv_abs",
        "spp1",
        S5,
        REAL,
    ),
    _n(
        "cri_visit_naive",
        "Criteo visit naive exposed-vs-control",
        UPL,
        _CRI.format("visit") + ".naive_exposed_vs_control_abs",
        "spp1",
        S5,
        REAL,
    ),
    _n(
        "cri_conv_itt",
        "Criteo conversion ITT (absolute)",
        UPL,
        _CRI.format("conversion") + ".itt_abs",
        "spp3",
        S5,
        REAL,
    ),
    _n(
        "cri_conv_rel",
        "Criteo conversion ITT (relative)",
        UPL,
        _CRI.format("conversion") + ".itt_rel",
        "spct0",
        S5,
        REAL,
    ),
    _n(
        "cri_n_train",
        "Criteo uplift train / test size (each)",
        UPL,
        "criteo.uplift.n_train",
        "int",
        S5,
        REAL,
    ),
    _n(
        "cri_qini_s",
        "Criteo S-learner Qini (visit)",
        UPL,
        "criteo.uplift.models.s.qini_coefficient",
        "e4",
        S5,
        REAL,
    ),
    _n(
        "cri_qini_s_lo",
        "Criteo S-learner Qini, 95% CI low",
        UPL,
        "criteo.uplift.models.s.qini_ci.ci_low",
        "e4",
        S5,
        REAL,
    ),
    _n(
        "cri_qini_s_hi",
        "Criteo S-learner Qini, 95% CI high",
        UPL,
        "criteo.uplift.models.s.qini_ci.ci_high",
        "e4",
        S5,
        REAL,
    ),
    _n(
        "cri_qini_x",
        "Criteo X-learner Qini (visit)",
        UPL,
        "criteo.uplift.models.x.qini_coefficient",
        "e4",
        S5,
        REAL,
    ),
    _n(
        "cri_rand_hi",
        "Criteo random-score Qini band, high",
        UPL,
        "criteo.uplift.random.qini_ci.ci_high",
        "e4",
        S5,
        REAL,
    ),
    _n(
        "cri_u10",
        "Criteo uplift@10% (S-learner, visit)",
        UPL,
        "criteo.uplift.models.s.uplift_at_k[k=0.1].uplift",
        "pp1",
        S5,
        REAL,
    ),
    _n(
        "cri_u10_over_ate",
        "Criteo uplift@10% / ATE",
        UPL,
        "summary.criteo.uplift_at_10_over_ate",
        "x1",
        S5,
        REAL,
    ),
    _n(
        "cri_qini_over_rand",
        "Criteo Qini / top of random band",
        UPL,
        "summary.criteo.qini_over_random_band",
        "x0",
        S5,
        REAL,
    ),
]


def load_outputs(outputs_dir: Path = OUTPUTS_DIR) -> dict[str, Any]:
    """Load every ``outputs/*.json`` file the spec refers to."""
    stems = {n.source for n in SPEC if n.source != "derived"}
    return {s: json.loads((outputs_dir / f"{s}.json").read_text()) for s in sorted(stems)}


def collect(outputs: dict[str, Any]) -> tuple[dict[str, float], dict[str, str]]:
    """Resolve every number. Returns (raw values, formatted strings) keyed by ``Number.key``."""
    raw: dict[str, Any] = {}
    for n in SPEC:
        if n.source != "derived":
            raw[n.key] = resolve(outputs[n.source], n.path)
    for n in SPEC:
        if n.fn is not None:
            raw[n.key] = n.fn(raw)
    fmt = {n.key: fmt_value(raw[n.key], n.fmt) for n in SPEC}
    return raw, fmt


def headline_markdown(fmt: dict[str, str]) -> str:
    """``outputs/headline_numbers.md``: every number with its source file and field."""
    lines = [
        "# Headline numbers (Phase 1)",
        "",
        "Generated by `make report` (`pipelines/run_report.py`) from `outputs/*.json`; do not "
        "edit by hand. StreamAds and AutoCreative are fictional and their data is simulated.",
        "",
        "**Basis** says how to quote a number: *estimate* = what an analyst would report from "
        "the simulated A/B data; *simulated truth* = uses the simulator's known ground truth, "
        'so quote it as validation ("in a simulation with known truth, ..."); *real data* = '
        "the public Criteo dataset (treatment = ad eligibility, not AI creatives).",
    ]
    section = None
    for n in SPEC:
        if n.key.startswith("_"):
            continue
        if n.section != section:
            section = n.section
            lines += [
                "",
                f"## {section}",
                "",
                "| Number | Value | Basis | Source file | Field |",
                "|---|---|---|---|---|",
            ]
        src = "—" if n.source == "derived" else f"`outputs/{n.source}.json`"
        lines.append(f"| {n.label} | {fmt[n.key]} | {n.basis} | {src} | `{n.path}` |")
    return "\n".join(lines) + "\n"
