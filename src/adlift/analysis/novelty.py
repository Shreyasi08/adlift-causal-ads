"""M4: novelty decay and frequency fatigue (observable data only).

* Weekly effects: each week's conversion indicator is compared between randomized arms, so
  every weekly estimate is a valid causal estimate of that week's effect.
* Decay model on relative lift: tau_t = tau_inf + (tau_0 - tau_inf) * exp(-lambda (t - 1)),
  fitted by inverse-variance weighted NLS on the weekly estimates.
* Uncertainty: viewer-level (cluster) Poisson bootstrap. A viewer's data enter the weekly
  estimates only through their 4-week conversion history (a 4-bit pattern), so viewers with
  the same arm and history are exchangeable. Resampling viewers with Poisson(1) weights
  therefore reduces exactly to drawing Poisson(count) for each of the 2 x 16 (arm, history)
  cells. That is fast at any N and keeps cross-week correlation within viewers.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from adlift.economics import ai_cost_per_viewer
from adlift.stats.ab_test import welch_test


# --------------------------------------------------------------------------- data shaping
def weekly_matrix(viewers: pd.DataFrame, panel: pd.DataFrame, col: str) -> np.ndarray:
    """(n_viewers, n_weeks) matrix of ``col`` from the panel; rows aligned to ``viewers``."""
    ids = viewers["viewer_id"].to_numpy()
    if not np.all(np.diff(ids) > 0):
        raise ValueError("viewers must be sorted by viewer_id")
    n_weeks = int(panel["week"].max())
    pos = np.searchsorted(ids, panel["viewer_id"].to_numpy())
    out = np.zeros((len(ids), n_weeks), dtype=panel[col].dtype)
    out[pos, panel["week"].to_numpy() - 1] = panel[col].to_numpy()
    return out


def history_cells(y: np.ndarray, t: np.ndarray) -> dict[str, np.ndarray]:
    """Counts of viewers per (arm, weekly-conversion history) cell.

    ``y`` is an (n, W) 0/1 matrix and ``t`` a boolean treatment vector. Returns the patterns
    (2^W, W) and the per-pattern counts in treatment and control.
    """
    n_weeks = y.shape[1]
    codes = (y.astype(np.int64) << np.arange(n_weeks)).sum(axis=1)
    k = 2**n_weeks
    patterns = (np.arange(k)[:, None] >> np.arange(n_weeks)) & 1
    return {
        "patterns": patterns.astype(float),
        "count_t": np.bincount(codes[t], minlength=k).astype(float),
        "count_c": np.bincount(codes[~t], minlength=k).astype(float),
    }


def lifts_from_counts(ct: np.ndarray, cc: np.ndarray, patterns: np.ndarray) -> np.ndarray:
    """Weekly relative lifts from (possibly reweighted) cell counts; works on (B, 2^W) arrays."""
    rt = (ct @ patterns) / ct.sum(axis=-1, keepdims=True)
    rc = (cc @ patterns) / cc.sum(axis=-1, keepdims=True)
    return rt / rc - 1


# --------------------------------------------------------------------------- weekly effects
def weekly_effects(y: np.ndarray, t: np.ndarray, alpha: float = 0.05) -> list[dict[str, Any]]:
    """Welch estimate of the effect on P(conversion in week w), for each week."""
    return [
        {"week": w + 1, **welch_test(y[t, w], y[~t, w], f"converted_week{w + 1}", alpha).to_dict()}
        for w in range(y.shape[1])
    ]


# --------------------------------------------------------------------------- decay model
def decay_curve(weeks: np.ndarray, tau_inf: float, tau_0: float, lam: float) -> np.ndarray:
    """tau_t = tau_inf + (tau_0 - tau_inf) * exp(-lam * (t - 1))."""
    return tau_inf + (tau_0 - tau_inf) * np.exp(-lam * (np.asarray(weeks, float) - 1))


def fit_decay(
    lifts: np.ndarray, se: np.ndarray, lam_bounds: tuple[float, float] = (0.05, 5.0)
) -> dict[str, Any]:
    """Inverse-variance weighted NLS fit of the decay model to weekly relative lifts.

    With 4 weekly points and 3 parameters there is 1 residual degree of freedom, so the
    model is weakly identified: lambda and tau_inf trade off against each other. lambda is
    bounded to keep the fit finite; fits that end on a bound are flagged.
    """
    weeks = np.arange(1, len(lifts) + 1)
    lifts, se = np.asarray(lifts, float), np.asarray(se, float)
    lo, hi = lam_bounds
    x0 = [lifts[-1], lifts[0], float(np.clip(0.7, lo, hi))]
    res = least_squares(
        lambda p: (lifts - decay_curve(weeks, *p)) / se,
        x0,
        bounds=([-1.0, -1.0, lo], [1.0, 1.0, hi]),
    )
    tau_inf, tau_0, lam = res.x
    lam_b = bool(np.isclose(lam, lo, rtol=1e-3) or np.isclose(lam, hi, rtol=1e-3))
    tau_b = bool(np.any(np.isclose(np.abs([tau_inf, tau_0]), 1.0, rtol=1e-3)))
    return {
        "tau_inf": float(tau_inf),
        "tau_0": float(tau_0),
        "lambda": float(lam),
        "lambda_at_bound": lam_b,
        "any_param_at_bound": lam_b or tau_b,
        "weighted_sse": float(2 * res.cost),
        "residual_df": int(len(lifts) - 3),
        "success": bool(res.success),
    }


def fit_decay_fixed_lambda(lifts: np.ndarray, se: np.ndarray, lam: float) -> np.ndarray:
    """WLS fit of (tau_inf, tau_0) with lambda fixed; ``lifts`` may be (W,) or (B, W).

    With lambda known the model is linear: tau_t = tau_inf * (1 - e_t) + tau_0 * e_t,
    e_t = exp(-lambda (t - 1)). Returns an array (..., 2) of [tau_inf, tau_0].
    """
    lifts = np.atleast_2d(np.asarray(lifts, float))
    weeks = np.arange(1, lifts.shape[1] + 1)
    e = np.exp(-lam * (weeks - 1))
    X = np.column_stack([1 - e, e]) / np.asarray(se, float)[:, None]
    coef = np.linalg.lstsq(X, (lifts / np.asarray(se, float)).T, rcond=None)[0].T
    return coef.squeeze()


def lambda_sensitivity(
    lifts: np.ndarray,
    se: np.ndarray,
    boot_lifts: np.ndarray,
    grid: np.ndarray,
    thresholds: dict[str, float],
    alpha: float,
) -> list[dict[str, Any]]:
    """tau_inf with bootstrap CIs for each fixed decay rate in ``grid``.

    Once lambda is fixed the model is linear, so tau_inf is well identified for that lambda;
    the spread across the grid shows how much the conclusion depends on the decay rate.
    """
    rows = []
    for lam in np.asarray(grid, float):
        point = fit_decay_fixed_lambda(lifts, se, lam)
        bt = fit_decay_fixed_lambda(boot_lifts, se, lam)[:, 0]
        rows.append(
            {
                "lambda": float(lam),
                "tau_inf": float(point[0]),
                "tau_0": float(point[1]),
                **{f"tau_inf_{k}": v for k, v in _ci(bt, alpha).items()},
                "p_tau_inf_gt": {k: float((bt > v).mean()) for k, v in thresholds.items()},
            }
        )
    return rows


def sensitivity_summary(rows: list[dict[str, Any]], lam_range: tuple[float, float]) -> dict:
    """Range of tau_inf (point and CI) and threshold probabilities over a lambda range."""
    sel = [r for r in rows if lam_range[0] - 1e-9 <= r["lambda"] <= lam_range[1] + 1e-9]
    keys = sel[0]["p_tau_inf_gt"].keys()
    return {
        "lambda_range": list(lam_range),
        "tau_inf_min": min(r["tau_inf"] for r in sel),
        "tau_inf_max": max(r["tau_inf"] for r in sel),
        "ci_low_min": min(r["tau_inf_ci_low"] for r in sel),
        "ci_high_max": max(r["tau_inf_ci_high"] for r in sel),
        "p_tau_inf_gt_min": {k: min(r["p_tau_inf_gt"][k] for r in sel) for k in keys},
        "p_tau_inf_gt_max": {k: max(r["p_tau_inf_gt"][k] for r in sel) for k in keys},
    }


def bootstrap_decay(
    cells: dict[str, np.ndarray],
    se: np.ndarray,
    n_boot: int,
    seed: int,
    lam_bounds: tuple[float, float],
) -> pd.DataFrame:
    """Viewer-level Poisson bootstrap of the weekly lifts and decay fit.

    Inverse-variance weights are held at the full-sample SEs, so every replicate solves the
    same weighted problem.
    """
    rng = np.random.default_rng(seed)
    ct = rng.poisson(cells["count_t"], size=(n_boot, len(cells["count_t"]))).astype(float)
    cc = rng.poisson(cells["count_c"], size=(n_boot, len(cells["count_c"]))).astype(float)
    lifts = lifts_from_counts(ct, cc, cells["patterns"])
    rows = []
    for b in range(n_boot):
        f = fit_decay(lifts[b], se, lam_bounds)
        rows.append({**{f"lift_week{w + 1}": lifts[b, w] for w in range(lifts.shape[1])}, **f})
    return pd.DataFrame(rows)


def summarize_bootstrap(boot: pd.DataFrame, alpha: float = 0.05) -> dict[str, Any]:
    """Percentile intervals and identification diagnostics for the bootstrap fits."""
    q = [100 * alpha / 2, 50, 100 * (1 - alpha / 2)]
    out: dict[str, Any] = {"n_boot": len(boot)}
    for p in ("tau_inf", "tau_0", "lambda"):
        lo, med, hi = np.percentile(boot[p], q)
        out[p] = {
            "ci_low": float(lo),
            "median": float(med),
            "ci_high": float(hi),
            "sd": float(boot[p].std(ddof=1)),
        }
    out["share_lambda_at_bound"] = float(boot["lambda_at_bound"].mean())
    out["share_any_param_at_bound"] = float(boot["any_param_at_bound"].mean())
    out["corr_tau_inf_lambda"] = float(np.corrcoef(boot["tau_inf"], boot["lambda"])[0, 1])
    out["tau_inf_quantiles"] = {
        f"p{int(k)}": float(np.percentile(boot["tau_inf"], k)) for k in (5, 10, 25, 50, 75, 90, 95)
    }
    return out


def _ci(x: np.ndarray, alpha: float) -> dict[str, float]:
    lo, med, hi = np.percentile(x, [100 * alpha / 2, 50, 100 * (1 - alpha / 2)])
    return {"ci_low": float(lo), "median": float(med), "ci_high": float(hi)}


def decay_analysis(
    y: np.ndarray,
    t: np.ndarray,
    ncfg: dict[str, Any],
    alpha: float,
    seed_offset: int = 0,
    fixed_lambda: float | None = None,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Weekly effects + point fit + bootstrap for one population (overall or a segment).

    If ``fixed_lambda`` is given, also fits the 2-parameter model with that decay rate (a
    sensitivity analysis that borrows the decay rate from the pooled fit).
    """
    weekly = weekly_effects(y, t, alpha)
    lifts = np.array([w["rel_effect"] for w in weekly])
    se = np.array([w["rel_se"] for w in weekly])
    bounds = tuple(ncfg["lambda_bounds"])
    fit = fit_decay(lifts, se, bounds)
    cells = history_cells(y, t)
    boot = bootstrap_decay(cells, se, ncfg["n_boot"], ncfg["seed"] + seed_offset, bounds)
    out_extra: dict[str, Any] = {}
    thresholds = thresholds or {}
    out_extra["p_tau_inf_gt"] = {
        k: float((boot["tau_inf"] > v).mean()) for k, v in thresholds.items()
    }
    lift_cols = [f"lift_week{w + 1}" for w in range(y.shape[1])]
    boot_lifts = boot[lift_cols].to_numpy()
    if "lambda_grid" in ncfg:
        lo, hi, n = ncfg["lambda_grid"]
        grid = np.round(np.linspace(lo, hi, int(n)), 4)
        out_extra["lambda_sensitivity"] = lambda_sensitivity(
            lifts, se, boot_lifts, grid, thresholds, alpha
        )
        out_extra["lambda_sensitivity_summary"] = sensitivity_summary(
            out_extra["lambda_sensitivity"], (float(lo), float(hi))
        )
    if fixed_lambda is not None:
        point = fit_decay_fixed_lambda(lifts, se, fixed_lambda)
        bcoef = fit_decay_fixed_lambda(boot_lifts, se, fixed_lambda)
        out_extra["fixed_lambda_fit"] = {
            "lambda": float(fixed_lambda),
            "tau_inf": float(point[0]),
            "tau_0": float(point[1]),
            "tau_inf_ci": _ci(bcoef[:, 0], alpha),
            "tau_0_ci": _ci(bcoef[:, 1], alpha),
            "p_tau_inf_gt": {k: float((bcoef[:, 0] > v).mean()) for k, v in thresholds.items()},
        }
    return {
        **out_extra,
        "n_treatment": int(t.sum()),
        "n_control": int((~t).sum()),
        "weekly": weekly,
        "fit": fit,
        "bootstrap": summarize_bootstrap(boot, alpha),
        "bootstrap_weekly_lift_sd": [
            float(boot[f"lift_week{w + 1}"].std(ddof=1)) for w in range(y.shape[1])
        ],
        "_boot": boot,  # dropped before writing JSON
    }


# --------------------------------------------------------------------------- fatigue
def exposure_effects(
    viewers: pd.DataFrame, y: np.ndarray, imps: np.ndarray, n_buckets: int, alpha: float
) -> dict[str, Any]:
    """Weekly lift by exposure bucket.

    (a) *Descriptive (post-treatment)*: for weeks 2..W, viewers bucketed by realized cumulative
        impressions in earlier weeks. Exposure happens after randomization and could itself be
        affected by treatment, so differences across buckets are not causal.
    (b) *Pre-treatment proxy*: buckets of ``ad_frequency`` (expected weekly impressions, known
        before the test); week-1 vs last-week lift per bucket is a valid subgroup comparison.
    """
    t = viewers["treatment"].to_numpy() == 1
    post = []
    for w in range(1, y.shape[1]):
        cum = imps[:, :w].sum(axis=1)
        edges = np.unique(np.quantile(cum, np.linspace(0, 1, n_buckets + 1)))
        b = np.clip(np.searchsorted(edges, cum, side="right") - 1, 0, len(edges) - 2)
        for k in range(len(edges) - 1):
            m = b == k
            e = welch_test(y[m & t, w], y[m & ~t, w], alpha=alpha)
            post.append(
                {
                    "week": w + 1,
                    "bucket": k + 1,
                    "cum_imps_low": float(edges[k]),
                    "cum_imps_high": float(edges[k + 1]),
                    "n": int(m.sum()),
                    "rel_effect": e.rel_effect,
                    "rel_ci_low": e.rel_ci_low,
                    "rel_ci_high": e.rel_ci_high,
                }
            )
    freq = viewers["ad_frequency"].to_numpy()
    edges = np.quantile(freq, np.linspace(0, 1, n_buckets + 1))
    b = np.clip(np.searchsorted(edges, freq, side="right") - 1, 0, n_buckets - 1)
    pre = []
    for k in range(n_buckets):
        m = b == k
        for w in (0, y.shape[1] - 1):
            e = welch_test(y[m & t, w], y[m & ~t, w], alpha=alpha)
            pre.append(
                {
                    "bucket": k + 1,
                    "ad_freq_low": float(edges[k]),
                    "ad_freq_high": float(edges[k + 1]),
                    "week": w + 1,
                    "n": int(m.sum()),
                    "rel_effect": e.rel_effect,
                    "rel_se": e.rel_se,
                    "rel_ci_low": e.rel_ci_low,
                    "rel_ci_high": e.rel_ci_high,
                }
            )
    return {
        "post_treatment_cumulative_exposure": post,
        "pre_treatment_ad_frequency": pre,
        "caveat": "Cumulative exposure is measured after randomization (post-treatment): "
        "viewers with more exposure differ systematically (heavier viewers), and exposure "
        "could itself respond to treatment, so bucket differences are descriptive, not "
        "causal. The ad_frequency buckets use a pre-treatment variable and are valid "
        "subgroups, but per-bucket weekly estimates are underpowered.",
    }


# --------------------------------------------------------------------------- decision inputs
def decision_inputs(
    boot_tau_inf: np.ndarray,
    viewers: pd.DataFrame,
    acfg: dict[str, Any],
    break_even: float,
    share_at_bound: float | None = None,
) -> dict[str, Any]:
    """Bootstrap probabilities that the steady-state lift clears key thresholds, and profit.

    These come from the free 3-parameter fit. If many bootstrap replicates end with a
    parameter on a bound, the probabilities depend on the bounds and are flagged as fragile.
    """
    econ, mpl = acfg["economics"], acfg["min_practical_lift_conversion"]
    t = viewers["treatment"].to_numpy() == 1
    c0 = float(viewers.loc[~t, "conversions"].mean())
    cost = ai_cost_per_viewer(float(viewers.loc[t, "impressions"].mean()), econ)
    profit_1m = (boot_tau_inf * c0 * econ["revenue_per_conversion"] - cost) * 1e6
    lo, med, hi = np.percentile(profit_1m, [2.5, 50, 97.5])
    return {
        "break_even_lift": break_even,
        "min_practical_lift": mpl,
        "p_tau_inf_gt_0": float((boot_tau_inf > 0).mean()),
        "p_tau_inf_gt_break_even": float((boot_tau_inf > break_even).mean()),
        "p_tau_inf_gt_min_practical": float((boot_tau_inf > mpl).mean()),
        "steady_state_profit_per_1m_viewers_4wk_usd": {
            "median": float(med),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "p_positive": float((profit_1m > 0).mean()),
        },
        "control_conversions_per_viewer_4wk": c0,
        "ai_cost_per_treated_viewer_4wk": cost,
        "note": "Relative steady-state lift is applied to 4-week conversions per viewer "
        "(the same approximation as the break-even calculation).",
        "share_replicates_at_bound": share_at_bound,
        "fragile": bool(share_at_bound is not None and share_at_bound > 0.05),
        "fragility_note": "FRAGILE: these probabilities come from the free 3-parameter fit, "
        f"where {share_at_bound:.0%} of bootstrap replicates end with a parameter on its "
        "bound, so they partly reflect the arbitrary lambda bounds. Base decisions on the "
        "fixed-lambda sensitivity range and the long-term holdout, not on these numbers."
        if share_at_bound is not None
        else None,
    }


def steady_state_profit(
    rows: list[dict[str, Any]], viewers: pd.DataFrame, acfg: dict[str, Any]
) -> dict[str, Any]:
    """Steady-state incremental profit per 1M treated viewers (4-week window) for each fixed
    lambda in the sensitivity grid, plus the range over the grid.

    profit = (tau_inf * control conversions per viewer * revenue - AI cost per viewer) * 1e6,
    the same approximation as the break-even calculation.
    """
    econ = acfg["economics"]
    t = viewers["treatment"].to_numpy() == 1
    c0 = float(viewers.loc[~t, "conversions"].mean())
    cost = ai_cost_per_viewer(float(viewers.loc[t, "impressions"].mean()), econ)

    def prof(tau: float) -> float:
        return (tau * c0 * econ["revenue_per_conversion"] - cost) * 1e6

    out = [
        {
            "lambda": r["lambda"],
            "profit": prof(r["tau_inf"]),
            "profit_ci_low": prof(r["tau_inf_ci_low"]),
            "profit_ci_high": prof(r["tau_inf_ci_high"]),
        }
        for r in rows
    ]
    return {
        "per_1m_treated_viewers_4wk_usd": out,
        "profit_min": min(r["profit"] for r in out),
        "profit_max": max(r["profit"] for r in out),
        "profit_ci_low_min": min(r["profit_ci_low"] for r in out),
        "profit_ci_high_max": max(r["profit_ci_high"] for r in out),
        "control_conversions_per_viewer_4wk": c0,
        "ai_cost_per_treated_viewer_4wk": cost,
    }


def holdout_resolution(
    tau_inf_ci: tuple[float, float],
    p0: float,
    acfg: dict[str, Any],
    tau_assumed: float,
    population_share: float = 1.0,
) -> dict[str, Any]:
    """Expected precision of the pre-registered long-term holdout vs the current interval.

    ``population_share`` scales the platform-wide launch population to the launched subset.
    """
    from scipy.stats import norm

    h = acfg["holdout"]
    n = h["launch_population"] * population_share
    n_c = n * h["share"]
    n_t = n - n_c
    p1 = p0 * (1 + tau_assumed)
    se_rel = np.sqrt(p0 * (1 - p0) / n_c + p1 * (1 - p1) / n_t) / p0
    half = float(norm.ppf(1 - acfg["alpha"] / 2) * se_rel)
    width_now = tau_inf_ci[1] - tau_inf_ci[0]
    return {
        "holdout_n_control": int(n_c),
        "holdout_n_treated": int(n_t),
        "holdout_window_weeks": h["window_weeks"],
        "holdout_expected_ci_half_width": half,
        "current_tau_inf_ci_width": float(width_now),
        "precision_gain_factor": float(width_now / (2 * half)),
        "why": "The holdout measures the steady-state lift directly, in weeks "
        f"{h['burn_in_weeks'] + 1}-{h['burn_in_weeks'] + h['window_weeks']} after launch, "
        "instead of extrapolating a 3-parameter curve from 4 noisy weekly points. Its "
        "interval does not depend on the decay model being right.",
    }


# --------------------------------------------------------------------------- orchestration
def run_novelty(viewers: pd.DataFrame, panel: pd.DataFrame, acfg: dict[str, Any]) -> dict[str, Any]:
    """Run the full M4 analysis (overall + configured segments)."""
    from adlift.economics import break_even_relative_lift

    ncfg, alpha = acfg["novelty"], acfg["alpha"]
    viewers = viewers.sort_values("viewer_id").reset_index(drop=True)
    y = (weekly_matrix(viewers, panel, "conversions") > 0).astype(np.int8)
    imps = weekly_matrix(viewers, panel, "impressions")
    t = viewers["treatment"].to_numpy() == 1

    ctrl = viewers.loc[~t]
    be = break_even_relative_lift(
        float(ctrl["conversions"].mean()), float(ctrl["impressions"].mean()), acfg["economics"]
    )
    thresholds = {
        "zero": 0.0,
        "break_even": be,
        "min_practical": acfg["min_practical_lift_conversion"],
    }
    overall = decay_analysis(y, t, ncfg, alpha, thresholds=thresholds)
    conv = viewers["converted"].to_numpy(float)
    naive = welch_test(conv[t], conv[~t], "converted", alpha).to_dict()
    week_last = overall["weekly"][-1]
    bs = overall["bootstrap"]["tau_inf"]
    comparison = [
        {
            "estimate": "naive 4-week lift (primary metric)",
            "target_estimand": "total_4wk",
            "value": naive["rel_effect"],
            "ci_low": naive["rel_ci_low"],
            "ci_high": naive["rel_ci_high"],
        },
        {
            "estimate": f"week-{y.shape[1]}-only lift",
            "target_estimand": f"week_{y.shape[1]}",
            "value": week_last["rel_effect"],
            "ci_low": week_last["rel_ci_low"],
            "ci_high": week_last["rel_ci_high"],
        },
        {
            "estimate": "fitted steady state tau_inf (bootstrap CI)",
            "target_estimand": "steady_state",
            "value": overall["fit"]["tau_inf"],
            "ci_low": bs["ci_low"],
            "ci_high": bs["ci_high"],
        },
    ]
    segments = {}
    seg_col = ncfg["segment_column"]
    for i, level in enumerate(ncfg["segments"], start=1):
        m = viewers[seg_col].astype(str).to_numpy() == level
        segments[level] = decay_analysis(
            y[m],
            t[m],
            ncfg,
            alpha,
            seed_offset=i,
            fixed_lambda=overall["fit"]["lambda"],
            thresholds=thresholds,
        )
    # Launch population (everyone except the excluded segments): steady state + profit range.
    launch = None
    if "launch_exclude" in ncfg:
        keep = np.ones(len(viewers), bool)
        for col, levels in ncfg["launch_exclude"].items():
            keep &= ~viewers[col].astype(str).isin(levels).to_numpy()
        lv = viewers.loc[keep]
        lctrl = lv.loc[lv["treatment"] == 0]
        be_l = break_even_relative_lift(
            float(lctrl["conversions"].mean()),
            float(lctrl["impressions"].mean()),
            acfg["economics"],
        )
        th_l = {**thresholds, "break_even": be_l}
        la = decay_analysis(
            y[keep],
            t[keep],
            ncfg,
            alpha,
            seed_offset=len(ncfg["segments"]) + 1,
            fixed_lambda=overall["fit"]["lambda"],
            thresholds=th_l,
        )
        lw = welch_test(conv[t & keep], conv[~t & keep], "converted", alpha).to_dict()
        launch = {
            "definition": "all viewers except "
            + ", ".join(f"{c} in {v}" for c, v in ncfg["launch_exclude"].items()),
            "share_of_viewers": float(keep.mean()),
            "break_even_lift": be_l,
            "naive_4wk": lw,
            **{k: v for k, v in la.items() if k != "_boot"},
            "steady_state_profit": steady_state_profit(la["lambda_sensitivity"], lv, acfg),
            "holdout": holdout_resolution(
                (la["bootstrap"]["tau_inf"]["ci_low"], la["bootstrap"]["tau_inf"]["ci_high"]),
                float(lctrl["converted"].mean()),
                acfg,
                max(la["fit"]["tau_inf"], 0.0),
                population_share=float(keep.mean()),
            ),
        }
    res = {
        "n_viewers": len(viewers),
        "overall": overall,
        "launch_population": launch,
        "naive_4wk": naive,
        "comparison": comparison,
        "naive_vs_fitted_overstatement_pp": naive["rel_effect"] - overall["fit"]["tau_inf"],
        "decision": decision_inputs(
            overall["_boot"]["tau_inf"].to_numpy(),
            viewers,
            acfg,
            be,
            overall["bootstrap"]["share_any_param_at_bound"],
        ),
        "exposure": exposure_effects(viewers, y, imps, ncfg["n_exposure_buckets"], alpha),
        "segments": segments,
        "segment_column": seg_col,
    }
    res["steady_state_profit"] = steady_state_profit(overall["lambda_sensitivity"], viewers, acfg)
    res["holdout"] = holdout_resolution(
        (bs["ci_low"], bs["ci_high"]),
        float(ctrl["converted"].mean()),
        acfg,
        max(overall["fit"]["tau_inf"], 0.0),
    )
    return res


def strip_private(obj: Any) -> Any:
    """Remove keys starting with '_' (e.g. raw bootstrap frames) before JSON serialisation."""
    if isinstance(obj, dict):
        return {k: strip_private(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [strip_private(v) for v in obj]
    return obj
