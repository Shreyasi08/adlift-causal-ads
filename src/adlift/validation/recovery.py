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
from scipy.optimize import least_squares
from scipy.stats import norm

from adlift.analysis.novelty import decay_curve, fit_decay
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


def implied_true_lambda(weekly: list[float], steady_state: float) -> dict[str, float]:
    """Decay rate implied by the true weekly effects.

    ``anchored``: tau_inf and tau_0 fixed at the true steady state and true week-1 effect,
    lambda fitted by least squares on the true weekly curve. ``free``: unweighted
    3-parameter fit to the 4 true weekly points (the population curve is a mixture of
    viewer-level decays, so it need not be exactly exponential).
    """
    w = np.asarray(weekly, float)
    weeks = np.arange(1, len(w) + 1)
    res = least_squares(
        lambda p: w - decay_curve(weeks, steady_state, w[0], p[0]), [1.0], bounds=([1e-3], [20])
    )
    free = fit_decay(w, np.ones_like(w), (1e-3, 20.0))
    return {
        "anchored": float(res.x[0]),
        "free": free["lambda"],
        "free_tau_inf": free["tau_inf"],
    }


def _own_truth(estimand: str, t: dict[str, Any]) -> float:
    if estimand == "total_4wk":
        return t["total_4wk"]
    if estimand == "steady_state":
        return t["steady_state"]
    return t["weekly"][int(estimand.split("_")[1]) - 1]


def novelty_truth_check(res: dict[str, Any], truth: dict[str, Any]) -> dict[str, Any]:
    """Compare M4 estimates with their own target estimands, the true steady state, the
    true weekly effects and the true decay rate."""
    to = truth["overall"]
    ss = to["steady_state"]
    rows = []
    for r in res["comparison"]:
        own = _own_truth(r["target_estimand"], to)
        rows.append(
            {
                **r,
                "own_estimand_truth": own,
                "covers_own_estimand": _covers(r["ci_low"], r["ci_high"], own),
                "error_vs_own_estimand_pp": (r["value"] - own) * 100,
                "truth_steady_state": ss,
                "covers_steady_state": _covers(r["ci_low"], r["ci_high"], ss),
                "error_vs_steady_state_pp": (r["value"] - ss) * 100,
            }
        )
    naive = res["naive_4wk"]["rel_effect"]
    o = res["overall"]
    weekly = [
        {
            "week": w["week"],
            "estimate": w["rel_effect"],
            "truth": tv,
            "z": (w["rel_effect"] - tv) / w["rel_se"],
            "covered": _covers(w["rel_ci_low"], w["rel_ci_high"], tv),
        }
        for w, tv in zip(o["weekly"], to["weekly"], strict=True)
    ]
    # Why is the fitted lambda off? Refit with the last week's estimate swapped for its truth.
    lifts = np.array([w["rel_effect"] for w in o["weekly"]])
    se = np.array([w["rel_se"] for w in o["weekly"]])
    swapped = lifts.copy()
    swapped[-1] = to["weekly"][-1]
    refit = fit_decay(swapped, se)
    true_lam = implied_true_lambda(to["weekly"], ss)
    lam = {
        "true_lambda": true_lam,
        "fitted_lambda": o["fit"]["lambda"],
        "fitted_lambda_ci": [
            o["bootstrap"]["lambda"]["ci_low"],
            o["bootstrap"]["lambda"]["ci_high"],
        ],
        "last_week_z": weekly[-1]["z"],
        "refit_with_last_week_at_truth": {"lambda": refit["lambda"], "tau_inf": refit["tau_inf"]},
    }
    segs = {}
    for level, s in res["segments"].items():
        ts = truth["segments"][level]
        tss = ts["steady_state"]
        segs[level] = {
            "truth_steady_state": tss,
            "true_lambda": implied_true_lambda(ts["weekly"], tss),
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
        "lambda": lam,
        "segments": segs,
        "naive_overstatement_vs_truth_pp": (naive - ss) * 100,
        "naive_overstatement_vs_truth_rel": naive / ss - 1,
        "true_4wk_overstatement_vs_truth_pp": (to["total_4wk"] - ss) * 100,
    }


# --------------------------------------------------------------------------- M5a
def load_true_cate(viewer_ids: np.ndarray, column: str = "true_tau_total") -> np.ndarray:
    """True per-viewer CATE (default: on P(converted within the test window)), aligned to ids."""
    gt = pd.read_parquet(
        GROUND_TRUTH_DIR / "viewer_true_tau.parquet", columns=["viewer_id", column]
    )
    return gt.set_index("viewer_id").loc[np.asarray(viewer_ids), column].to_numpy(float)


def uplift_truth_check(res: dict[str, Any], tau_true: np.ndarray, n_points: int) -> dict[str, Any]:
    """Score M5a CATE models, segment tables and policies against the true per-viewer CATE."""
    from adlift.uplift.evaluation import binned_effects, tau_metrics, uplift_curve
    from adlift.uplift.policy import profit_curve, threshold_policy, true_policy_profit

    y, t, test = res["_y"], res["_t"], res["_test"]
    pol = res["policy"]
    value, cost = pol["value_per_incremental_converter"], res["_cost"]
    oracle_curve = uplift_curve(y, t, tau_true, n_points)
    out: dict[str, Any] = {
        "true_ate_test": float(tau_true.mean()),
        "oracle_qini_coefficient": oracle_curve["qini_coefficient"],
        "oracle_curve": {k: oracle_curve[k].tolist() for k in ("fraction", "uplift", "qini")},
        "models": {},
    }
    for name, tau in res["_tau_hats"].items():
        out["models"][name] = {
            **tau_metrics(tau, tau_true),
            "qini_share_of_oracle": res["models"][name]["qini_coefficient"]
            / oracle_curve["qini_coefficient"],
            "binned_true": [b["mean_true"] for b in binned_effects(y, t, tau, 10, tau_true)],
        }
    segs = {}
    for name, rows in res["segments"].items():
        cols = name.split(" x ")
        key = test[cols].astype(str).agg(" | ".join, axis=1).to_numpy()
        segs[name] = [
            {
                "segment": r["segment"],
                "true": float(tau_true[key == r["segment"]].mean()),
                "observed_ci_covers_truth": bool(
                    r["observed_ci_low"]
                    <= tau_true[key == r["segment"]].mean()
                    <= r["observed_ci_high"]
                ),
            }
            for r in rows
        ]
    out["segments"] = segs
    oracle_pi = threshold_policy(tau_true, value, cost)
    rows = [
        {
            "policy": r["policy"],
            "kind": r.get("kind"),
            "true_profit_per_viewer": true_policy_profit(pi, tau_true, value, cost),
        }
        for r, pi in zip(pol["rows"], res["_policies"].values(), strict=True)
    ]
    rows.append(
        {
            "policy": "oracle: treat if true tau x value > cost",
            "kind": "oracle",
            "true_profit_per_viewer": true_policy_profit(oracle_pi, tau_true, value, cost),
            "share_targeted": float(oracle_pi.mean()),
        }
    )
    out["policy_rows"] = rows
    fr = np.linspace(0, 1, n_points + 1)
    best = res["best_model"]
    out["profit_curves_true"] = {
        name: profit_curve(tau, value, cost, fr, tau_true=tau_true)["true_profit"].tolist()
        for name, tau in res["_tau_hats"].items()
    }
    out["profit_curves_true"]["oracle"] = profit_curve(
        tau_true, value, cost, fr, tau_true=tau_true
    )["true_profit"].tolist()
    out["best_model"] = best
    return out
