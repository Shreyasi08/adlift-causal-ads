"""M3: viewer-level A/B test analysis of AutoCreative (observable data only).

Each function takes the viewer-level summary table (``data/simulated/viewers.parquet``) and
the analysis config, and returns JSON-serialisable dicts. :func:`run_viewer_ab` runs the
whole pre-registered plan in order (SRM first).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from adlift.economics import ai_cost_per_viewer, break_even_relative_lift
from adlift.stats.ab_test import (
    EffectEstimate,
    levene_test,
    mann_whitney,
    shapiro_subsample,
    welch_test,
)
from adlift.stats.bootstrap import bootstrap_mean_diff
from adlift.stats.cuped import cuped_estimate, regression_adjusted_estimate
from adlift.stats.delta_method import ratio_metric_test
from adlift.stats.multiple_testing import holm
from adlift.stats.srm import srm_by_group, srm_test

# name: (numerator, denominator, naive SE model)
RATIO_METRICS = {
    "ctr": ("clicks", "impressions", "binomial"),
    "vtr": ("completed_views", "impressions", "binomial"),
    "skip_rate": ("skips", "impressions", "binomial"),
    "negative_feedback_rate": ("negative_feedback", "impressions", "poisson"),
}


def _arms(v: pd.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray]:
    t = v["treatment"].to_numpy() == 1
    y = v[col].to_numpy(float)
    return y[t], y[~t]


# --------------------------------------------------------------------------- 1. SRM
def srm_checks(v: pd.DataFrame, acfg: dict[str, Any]) -> dict[str, Any]:
    """Overall and per-device sample-ratio-mismatch tests (pre-treatment attribute)."""
    a = acfg["srm_alpha"]
    nt = int((v["treatment"] == 1).sum())
    overall = srm_test(nt, len(v) - nt, 0.5, a)
    by_device = srm_by_group(v, "device", alpha=a)
    return {
        "alpha": a,
        "overall": overall,
        "by_device": by_device.to_dict(orient="records"),
        "passed": bool(overall["passed"] and by_device["passed"].all()),
    }


# --------------------------------------------------------------------------- 2. assumptions
def assumption_checks(v: pd.DataFrame, acfg: dict[str, Any]) -> dict[str, Any]:
    """Normality (Shapiro on a subsample), equal variances (Levene), and a CLT check."""
    rng = np.random.default_rng(acfg["bootstrap"]["seed"])
    n_sh = acfg["viewer_ab"]["shapiro_n"]
    org_t, org_c = _arms(v, "organic_minutes")
    conv_t, conv_c = _arms(v, "converted")
    return {
        "shapiro_organic_minutes_control": shapiro_subsample(org_c, n_sh, rng),
        "levene_organic_minutes": levene_test(org_t, org_c),
        "levene_converted": levene_test(conv_t, conv_c),
        "n_per_arm": {"treatment": len(org_t), "control": len(org_c)},
    }


def heavy_tail_comparison(v: pd.DataFrame, acfg: dict[str, Any]) -> dict[str, Any]:
    """Organic watch minutes: Welch vs Mann-Whitney vs bootstrap."""
    org_t, org_c = _arms(v, "organic_minutes")
    b = acfg["bootstrap"]
    return {
        "welch": welch_test(org_t, org_c, "organic_minutes", acfg["alpha"]).to_dict(),
        "mann_whitney": mann_whitney(org_t, org_c),
        "bootstrap": bootstrap_mean_diff(org_t, org_c, b["n_resamples"], b["seed"], acfg["alpha"]),
    }


# --------------------------------------------------------------------------- 3-4. primary + VR
def variance_reduction_comparison(v: pd.DataFrame, acfg: dict[str, Any]) -> dict[str, Any]:
    """Unadjusted vs CUPED (one covariate) vs Lin regression adjustment (many covariates)."""
    cfg = acfg["viewer_ab"]
    t = v["treatment"].to_numpy()
    X = v[cfg["regression_covariates"]].to_numpy(float)
    out: dict[str, Any] = {}
    for metric, cuped_cov in (
        ("converted", cfg["cuped_covariate_primary"]),
        ("organic_minutes", cfg["cuped_covariate_organic"]),
    ):
        y = v[metric].to_numpy(float)
        y_t, y_c = _arms(v, metric)
        ests = [
            welch_test(y_t, y_c, metric, acfg["alpha"], method="unadjusted"),
            cuped_estimate(
                y,
                v[cuped_cov].to_numpy(float),
                t,
                metric,
                acfg["alpha"],
                method=f"cuped_{cuped_cov}",
            ),
            regression_adjusted_estimate(y, t, X, metric, acfg["alpha"]),
        ]
        base_se = ests[0].se
        out[metric] = [
            {
                **e.to_dict(),
                "variance_reduction": 1 - (e.se / base_se) ** 2,
                "ci_width_ratio": e.se / base_se,
            }
            for e in ests
        ]
    return out


# --------------------------------------------------------------------------- 5. ratio metrics
def ratio_metrics(v: pd.DataFrame, acfg: dict[str, Any]) -> dict[str, Any]:
    """Delta-method vs naive SEs for CTR, VTR, skip rate, negative-feedback rate."""
    t = v["treatment"].to_numpy() == 1
    out = {}
    for name, (num, den, kind) in RATIO_METRICS.items():
        n, d = v[num].to_numpy(float), v[den].to_numpy(float)
        res = ratio_metric_test(n[t], d[t], n[~t], d[~t], name, acfg["alpha"], kind)
        out[name] = {
            "delta": res["delta"].to_dict(),
            "naive": res["naive"].to_dict(),
            "se_ratio_delta_over_naive": res["se_ratio_delta_over_naive"],
        }
    sec = acfg["secondary_metrics"]
    adj = holm([out[m]["delta"]["p_value"] for m in sec])
    for m, p in zip(sec, adj, strict=True):
        out[m]["holm_p_value"] = float(p)
        out[m]["significant_after_holm"] = bool(p < acfg["alpha"])
    return out


# --------------------------------------------------------------------------- 6. guardrails
def _noninferiority_p(est: float, se: float, bound: float, harm_is_increase: bool) -> float:
    """One-sided p for H0: effect is at/over the harm bound (reject => guardrail passes)."""
    z = (bound - est) / se if harm_is_increase else (est - bound) / se
    return float(norm.sf(z))


def _ratio_delta(v: pd.DataFrame, name: str, alpha: float) -> dict[str, Any]:
    """Delta-method estimate (dict) for one ratio metric on the rows of ``v``."""
    num, den, kind = RATIO_METRICS[name]
    t = v["treatment"].to_numpy() == 1
    n, d = v[num].to_numpy(float), v[den].to_numpy(float)
    return ratio_metric_test(n[t], d[t], n[~t], d[~t], name, alpha, kind)["delta"].to_dict()


def _guardrail_rows(
    v: pd.DataFrame, acfg: dict[str, Any], ratios: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Unadjusted guardrail estimates vs thresholds (no multiplicity correction yet)."""
    g, alpha = acfg["guardrails"], acfg["alpha"]
    org_t, org_c = _arms(v, "organic_minutes")
    organic = welch_test(org_t, org_c, "organic_minutes", alpha).to_dict()
    if ratios is None:
        skip, nfb = (
            _ratio_delta(v, "skip_rate", alpha),
            _ratio_delta(v, "negative_feedback_rate", alpha),
        )
    else:
        skip, nfb = ratios["skip_rate"]["delta"], ratios["negative_feedback_rate"]["delta"]
    specs = [
        ("skip_rate", "absolute", skip, "abs", g["skip_rate"]["max_abs_increase"], True),
        (
            "organic_watch_minutes",
            "relative",
            organic,
            "rel",
            -g["organic_watch_minutes"]["max_rel_decrease"],
            False,
        ),
        (
            "negative_feedback_per_1k",
            "relative",
            nfb,
            "rel",
            g["negative_feedback_per_1k"]["max_rel_increase"],
            True,
        ),
    ]
    rows = []
    for name, scale, e, kind, thr, harm_up in specs:
        est = e["abs_effect"] if kind == "abs" else e["rel_effect"]
        se = e["se"] if kind == "abs" else e["rel_se"]
        lo = e["ci_low"] if kind == "abs" else e["rel_ci_low"]
        hi = e["ci_high"] if kind == "abs" else e["rel_ci_high"]
        rows.append(
            {
                "guardrail": name,
                "scale": scale,
                "estimate": est,
                "se": se,
                "ci_low": lo,
                "ci_high": hi,
                "threshold": thr,
                "harm_is_increase": harm_up,
                "p_noninferiority": _noninferiority_p(est, se, thr, harm_up),
                # Whole 95% CI beyond the threshold in the harmful direction: a confirmed breach.
                "breach_confirmed": bool(lo > thr if harm_up else hi < thr),
            }
        )
    return rows


def _holm_guardrails(rows: list[dict[str, Any]], alpha: float) -> list[dict[str, Any]]:
    """Holm-adjust non-inferiority p-values across ``rows``; add pass flags and bounds."""
    z_bonf = norm.ppf(1 - alpha / len(rows))
    adj = holm([r["p_noninferiority"] for r in rows])
    for r, p in zip(rows, adj, strict=True):
        sign = 1 if r["harm_is_increase"] else -1
        r["worst_case_bound"] = r["estimate"] + sign * z_bonf * r["se"]  # one-sided, alpha/m
        r["holm_p_value"] = float(p)
        r["passed"] = bool(p < alpha)
        # pass: safety shown; breach: harm shown; inconclusive: neither (typically underpowered).
        r["status"] = (
            "breach" if r["breach_confirmed"] else ("pass" if r["passed"] else "inconclusive")
        )
    return rows


def guardrails(v: pd.DataFrame, ratios: dict[str, Any], acfg: dict[str, Any]) -> dict[str, Any]:
    """Pre-registered guardrails: non-inferiority tests, Holm across the three guardrails."""
    rows = _holm_guardrails(_guardrail_rows(v, acfg, ratios), acfg["alpha"])
    return {"rows": rows, "all_passed": all(r["passed"] for r in rows)}


def segment_guardrails(v: pd.DataFrame, acfg: dict[str, Any], by: str = "device") -> dict[str, Any]:
    """Guardrails within each level of ``by`` (device x guardrail), Holm across all cells.

    Diagnostic rather than pre-registered as a launch gate, but a confirmed breach in a
    segment (whole CI beyond the threshold) blocks launching to that segment.
    """
    rows = []
    for level, g in v.groupby(by, observed=True):
        rows.extend({by: str(level), **r} for r in _guardrail_rows(g, acfg))
    rows = _holm_guardrails(rows, acfg["alpha"])
    breaches = [f"{r[by]}:{r['guardrail']}" for r in rows if r["breach_confirmed"]]
    return {
        "by": by,
        "n_tests": len(rows),
        "rows": rows,
        "confirmed_breaches": breaches,
        "all_passed": all(r["passed"] for r in rows),
        "note": "passed = non-inferiority rejected after Holm across all segment x guardrail "
        "cells; "
        "breach_confirmed = entire 95% CI beyond the threshold in the harmful direction; "
        "inconclusive = neither (the segment is too small to demonstrate safety).",
    }


# --------------------------------------------------------------------------- 7. practical sig.
def practical_significance(
    v: pd.DataFrame, primary: dict[str, Any], acfg: dict[str, Any]
) -> dict[str, Any]:
    """Compare the primary lift CI with break-even and the minimum practical lift; profit."""
    econ, alpha = acfg["economics"], acfg["alpha"]
    conv_t, conv_c = _arms(v, "conversions")
    imp_t, imp_c = _arms(v, "impressions")
    counts = welch_test(conv_t, conv_c, "conversions_per_viewer", alpha).to_dict()
    be = break_even_relative_lift(conv_c.mean(), imp_c.mean(), econ)
    mpl = acfg["min_practical_lift_conversion"]
    cost_pv = ai_cost_per_viewer(imp_t.mean(), econ)
    rev = econ["revenue_per_conversion"]
    n_t = len(conv_t)
    profit_pv = [counts[k] * rev - cost_pv for k in ("abs_effect", "ci_low", "ci_high")]

    lo, hi = primary["rel_ci_low"], primary["rel_ci_high"]
    if lo > mpl:
        verdict = "CI entirely above the minimum practical lift"
    elif lo > be:
        verdict = "CI above break-even but overlaps the minimum practical lift"
    elif lo > 0:
        verdict = "significant but CI overlaps break-even"
    elif hi < 0:
        verdict = "significant harm"
    else:
        verdict = "inconclusive (CI includes zero)"
    return {
        "primary_rel_lift": primary["rel_effect"],
        "primary_rel_ci": [lo, hi],
        "min_practical_lift": mpl,
        "break_even_lift": be,
        "verdict": verdict,
        "conversions_per_viewer": counts,
        "ai_cost_per_treated_viewer": cost_pv,
        "profit_per_treated_viewer": dict(
            zip(("estimate", "ci_low", "ci_high"), profit_pv, strict=True)
        ),
        "n_treated": n_t,
        "incremental_conversions_in_test": {
            "estimate": counts["abs_effect"] * n_t,
            "ci_low": counts["ci_low"] * n_t,
            "ci_high": counts["ci_high"] * n_t,
        },
        "incremental_profit_in_test_usd": {
            k: p * n_t for k, p in zip(("estimate", "ci_low", "ci_high"), profit_pv, strict=True)
        },
        "incremental_profit_per_1m_viewers_usd": {
            k: p * 1e6 for k, p in zip(("estimate", "ci_low", "ci_high"), profit_pv, strict=True)
        },
        "note": "4-week window, includes the novelty premium; the launch rule uses the "
        "steady-state lift (M4).",
    }


# --------------------------------------------------------------------------- 8. segments
def segment_analysis(v: pd.DataFrame, acfg: dict[str, Any]) -> dict[str, Any]:
    """Primary-metric lift in pre-registered segments, Holm-adjusted across all cuts."""
    rows = []
    for col in acfg["preregistered_segments"]:
        for level, g in v.groupby(col, observed=True):
            y_t, y_c = _arms(g, "converted")
            e = welch_test(y_t, y_c, "converted", acfg["alpha"]).to_dict()
            rows.append({"segment": col, "value": str(level), **e})
    adj = holm([r["p_value"] for r in rows])
    for r, p in zip(rows, adj, strict=True):
        r["holm_p_value"] = float(p)
    return {
        "n_tests": len(rows),
        "rows": rows,
        "warning": "Exploratory: pre-registered cuts only, Holm-adjusted across all segment tests. "
        "Segments are not powered individually; do not launch/withhold on a segment result "
        "alone (see M5 for honest heterogeneity estimation).",
    }


# --------------------------------------------------------------------------- orchestration
def key_results_table(res: dict[str, Any]) -> pd.DataFrame:
    """One row per headline estimate (primary + secondary + ratio metrics)."""
    rows = []
    for e in res["variance_reduction"]["converted"]:
        rows.append(("conversion_rate (primary)", e["method"], e))
    for m in ("ctr", "vtr"):
        e = res["ratio_metrics"][m]["delta"]
        rows.append(
            (
                f"{m} (secondary)",
                "delta_method",
                {**e, "holm_p_value": res["ratio_metrics"][m]["holm_p_value"]},
            )
        )
    rows.append(
        (
            "conversions_per_viewer",
            "unadjusted",
            res["practical_significance"]["conversions_per_viewer"],
        )
    )
    out = []
    for metric, method, e in rows:
        out.append(
            {
                "metric": metric,
                "method": method,
                "control": e["control_mean"],
                "treatment": e["treatment_mean"],
                "abs_effect": e["abs_effect"],
                "abs_ci": f"[{e['ci_low']:.5f}, {e['ci_high']:.5f}]",
                "rel_effect": e["rel_effect"],
                "rel_ci_low": e["rel_ci_low"],
                "rel_ci_high": e["rel_ci_high"],
                "p_value": e["p_value"],
                "holm_p_value": e.get("holm_p_value"),
            }
        )
    return pd.DataFrame(out)


def run_viewer_ab(v: pd.DataFrame, acfg: dict[str, Any]) -> dict[str, Any]:
    """Run the pre-registered M3 analysis plan; SRM is checked first."""
    res: dict[str, Any] = {"n_viewers": len(v), "srm": srm_checks(v, acfg)}
    if not res["srm"]["passed"]:
        res["halted"] = "SRM failed: results are not trustworthy; investigate before analysis."
        return res
    res["assumptions"] = assumption_checks(v, acfg)
    res["heavy_tail_organic_minutes"] = heavy_tail_comparison(v, acfg)
    res["variance_reduction"] = variance_reduction_comparison(v, acfg)
    primary = next(
        e
        for e in res["variance_reduction"]["converted"]
        if e["method"] == acfg["viewer_ab"]["primary_estimator"]
    )
    res["primary"] = primary
    res["ratio_metrics"] = ratio_metrics(v, acfg)
    res["guardrails"] = guardrails(v, res["ratio_metrics"], acfg)
    res["segment_guardrails"] = segment_guardrails(v, acfg, "device")
    res["practical_significance"] = practical_significance(v, primary, acfg)
    res["segments"] = segment_analysis(v, acfg)
    return res


def as_estimate(d: dict[str, Any]) -> EffectEstimate:
    """Rebuild an :class:`EffectEstimate` from its dict form (ignores extra keys)."""
    fields = EffectEstimate.__dataclass_fields__
    return EffectEstimate(**{k: d[k] for k in fields})
