"""Score estimators against simulated ground truth (the only analysis code allowed to read it).

* :func:`truth_check` - do the main run's CIs cover the true effects?
* :func:`coverage_study` - empirical 95% CI coverage over repeated simulations.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from adlift.simulate.ground_truth import GROUND_TRUTH_DIR
from adlift.simulate.viewers import simulate_viewer_experiment
from adlift.stats.ab_test import welch_test
from adlift.stats.cuped import cuped_estimate, regression_adjusted_estimate
from adlift.stats.delta_method import ratio_metric_test


def load_true_effects() -> dict[str, Any]:
    """Population true effects for the configured simulation, read from data/ground_truth/."""
    ate = pd.read_parquet(GROUND_TRUTH_DIR / "ate_by_week.parquet").set_index("horizon")
    cal = json.loads((GROUND_TRUTH_DIR / "calibration.json").read_text())
    return {
        "conversion_abs": float(ate.loc["total_4wk", "ate_abs"]),
        "conversion_rel": float(ate.loc["total_4wk", "lift_rel"]),
        "ate_by_week": ate.reset_index().to_dict(orient="records"),
        **{f"ratio_{k}": v for k, v in cal["ratio_metrics"].items()},
    }


def _covers(lo: float, hi: float, truth: float) -> bool:
    return bool(lo <= truth <= hi)


def truth_check(results: dict[str, Any], truth: dict[str, Any]) -> list[dict[str, Any]]:
    """Whether each headline CI in the M3 results covers the true value."""
    rows = []
    for e in results["variance_reduction"]["converted"]:
        rows.append(
            {
                "metric": "conversion_rate",
                "method": e["method"],
                "estimate": e["abs_effect"],
                "ci_low": e["ci_low"],
                "ci_high": e["ci_high"],
                "truth": truth["conversion_abs"],
            }
        )
    for m, key in (
        ("ctr", "ratio_ctr_diff"),
        ("skip_rate", "ratio_skip_rate_diff"),
        ("vtr", "ratio_vtr_diff"),
    ):
        for kind in ("delta", "naive"):
            e = results["ratio_metrics"][m][kind]
            rows.append(
                {
                    "metric": m,
                    "method": e["method"],
                    "estimate": e["abs_effect"],
                    "ci_low": e["ci_low"],
                    "ci_high": e["ci_high"],
                    "truth": truth[key],
                }
            )
    for r in rows:
        r["covered"] = _covers(r["ci_low"], r["ci_high"], r["truth"])
    return rows


def _replicate(sim_cfg: dict[str, Any], acfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """One simulation + all estimators; returns (method, estimate, CI, truth) rows."""
    sim = simulate_viewer_experiment(sim_cfg, seed=seed)
    v, cal = sim.viewers, sim.truth.calibration["ratio_metrics"]
    ate = sim.truth.ate_by_week.set_index("horizon").loc["total_4wk", "ate_abs"]
    vcfg, alpha = acfg["viewer_ab"], acfg["alpha"]
    t = v["treatment"].to_numpy() == 1
    X = v[vcfg["regression_covariates"]].to_numpy(float)
    conv = v["converted"].to_numpy(float)
    org = v["organic_minutes"].to_numpy(float)

    ests = [
        ("conversion_rate", "unadjusted (Welch)", welch_test(conv[t], conv[~t], alpha=alpha), ate),
        (
            "conversion_rate",
            "CUPED (pre_converted)",
            cuped_estimate(
                conv, v[vcfg["cuped_covariate_primary"]].to_numpy(float), t, alpha=alpha
            ),
            ate,
        ),
        (
            "conversion_rate",
            "regression adjustment (Lin)",
            regression_adjusted_estimate(conv, t, X, alpha=alpha),
            ate,
        ),
        ("organic_minutes", "unadjusted (Welch)", welch_test(org[t], org[~t], alpha=alpha), 0.0),
        (
            "organic_minutes",
            "CUPED (pre_watch_minutes)",
            cuped_estimate(org, v[vcfg["cuped_covariate_organic"]].to_numpy(float), t, alpha=alpha),
            0.0,
        ),
    ]
    for m, num, den, kind, key in (
        ("ctr", "clicks", "impressions", "binomial", "ctr_diff"),
        ("skip_rate", "skips", "impressions", "binomial", "skip_rate_diff"),
    ):
        n, d = v[num].to_numpy(float), v[den].to_numpy(float)
        res = ratio_metric_test(n[t], d[t], n[~t], d[~t], m, alpha, kind)
        ests.append((m, "delta method", res["delta"], cal[key]))
        ests.append((m, "naive iid-impression SE", res["naive"], cal[key]))
    return [
        {
            "seed": seed,
            "metric": m,
            "method": meth,
            "estimate": e.abs_effect,
            "ci_low": e.ci_low,
            "ci_high": e.ci_high,
            "truth": truth,
            "covered": _covers(e.ci_low, e.ci_high, truth),
        }
        for m, meth, e, truth in ests
    ]


def wilson_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n."""
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return float(centre - half), float(centre + half)


def coverage_study(
    sim_cfg: dict[str, Any],
    acfg: dict[str, Any],
    n_sims: int,
    n_viewers: int,
    seed: int,
    progress: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Empirical CI coverage over ``n_sims`` simulations of ``n_viewers`` viewers each.

    Returns (summary by metric/method, all replicate rows).
    """
    cfg = copy.deepcopy(sim_cfg)
    cfg["viewers"]["n_viewers"] = n_viewers
    cfg["viewers"]["inject_srm"] = False
    rows = []
    for i in range(n_sims):
        rows.extend(_replicate(cfg, acfg, seed + i))
        if progress and (i + 1) % 20 == 0:
            print(f"  coverage: {i + 1}/{n_sims} simulations", flush=True)
    reps = pd.DataFrame(rows)
    summary = []
    for (metric, method), g in reps.groupby(["metric", "method"], sort=False):
        k, n = int(g["covered"].sum()), len(g)
        lo, hi = wilson_interval(k, n)
        summary.append(
            {
                "metric": metric,
                "method": method,
                "n_sims": n,
                "coverage": k / n,
                "coverage_ci_low": lo,
                "coverage_ci_high": hi,
                "mean_ci_width": float((g["ci_high"] - g["ci_low"]).mean()),
                "empirical_sd_of_estimate": float(g["estimate"].std(ddof=1)),
                "mean_reported_se": float(
                    ((g["ci_high"] - g["ci_low"]) / (2 * norm.ppf(0.975))).mean()
                ),
                "bias": float((g["estimate"] - g["truth"]).mean()),
            }
        )
    return pd.DataFrame(summary), reps


# --------------------------------------------------------------------------- M4
def load_true_decay(segment_column: str, segments: list[str]) -> dict[str, Any]:
    """True weekly relative lifts and steady state, overall and for the given segments."""
    ate = pd.read_parquet(GROUND_TRUTH_DIR / "ate_by_week.parquet").set_index("horizon")
    seg = pd.read_parquet(GROUND_TRUTH_DIR / "ate_by_segment.parquet")
    weeks = sorted(h for h in ate.index if h.startswith("week_"))

    def _pack(df: pd.DataFrame) -> dict[str, Any]:
        return {
            "weekly": [float(df.loc[w, "lift_rel"]) for w in weeks],
            "steady_state": float(df.loc["steady_state", "lift_rel"]),
            "total_4wk": float(df.loc["total_4wk", "lift_rel"]),
        }

    out = {"overall": _pack(ate), "segments": {}}
    for level in segments:
        s = seg[(seg["segment"] == segment_column) & (seg["value"] == level)].set_index("horizon")
        out["segments"][level] = _pack(s)
    return out


def novelty_truth_check(res: dict[str, Any], truth: dict[str, Any]) -> dict[str, Any]:
    """Compare M4 estimates with the true steady state and weekly effects."""
    ss = truth["overall"]["steady_state"]
    rows = [
        {
            **r,
            "truth_steady_state": ss,
            "covers_truth": _covers(r["ci_low"], r["ci_high"], ss),
            "error_vs_steady_state_pp": (r["value"] - ss) * 100,
        }
        for r in res["comparison"]
    ]
    rows.append(
        {
            "estimate": "truth: steady-state lift",
            "value": ss,
            "ci_low": None,
            "ci_high": None,
            "truth_steady_state": ss,
            "covers_truth": None,
            "error_vs_steady_state_pp": 0.0,
        }
    )
    naive = res["naive_4wk"]["rel_effect"]
    weekly = [
        {
            "week": w["week"],
            "estimate": w["rel_effect"],
            "truth": tv,
            "covered": _covers(w["rel_ci_low"], w["rel_ci_high"], tv),
        }
        for w, tv in zip(res["overall"]["weekly"], truth["overall"]["weekly"], strict=True)
    ]
    segs = {}
    for level, s in res["segments"].items():
        tss = truth["segments"][level]["steady_state"]
        segs[level] = {
            "truth_steady_state": tss,
            "free_fit_tau_inf": s["fit"]["tau_inf"],
            "free_fit_ci_covers": _covers(
                s["bootstrap"]["tau_inf"]["ci_low"], s["bootstrap"]["tau_inf"]["ci_high"], tss
            ),
            "fixed_lambda_tau_inf": s["fixed_lambda_fit"]["tau_inf"],
            "fixed_lambda_ci_covers": _covers(
                s["fixed_lambda_fit"]["tau_inf_ci"]["ci_low"],
                s["fixed_lambda_fit"]["tau_inf_ci"]["ci_high"],
                tss,
            ),
        }
    return {
        "comparison": rows,
        "weekly": weekly,
        "segments": segs,
        "naive_overstatement_vs_truth_pp": (naive - ss) * 100,
        "naive_overstatement_vs_truth_rel": naive / ss - 1,
        "true_4wk_overstatement_vs_truth_pp": (truth["overall"]["total_4wk"] - ss) * 100,
    }
