"""True treatment-effect functions tau(x, t) for the viewer experiment (PRD §7.1).

Model (per viewer i, week t):

* Impressions ~ Poisson(m_i), clicks | impressions ~ Binomial(p_i), each click converts with
  probability q_i, plus an independent direct (view-through) conversion with probability d_i.
  Because Poisson thinning keeps clicks Poisson(m_i p_i), the weekly probability of >=1
  conversion has the closed form ``P = 1 - exp(-m p q) * (1 - d)``, so true effects are
  computed exactly rather than by Monte Carlo.
* Treatment adds ``tau_it`` to logit(p_i) and multiplies d_i by exp(tau_it).
* ``tau_it = h(x_i) * [s_inf + (s_0 - s_inf) * exp(-lambda_i (t - 1))]`` where h(x) is the
  heterogeneity weight, s_0 / s_inf are scales calibrated so the population relative lift
  in weekly conversion equals the configured week-1 and steady-state targets, and
  ``lambda_i = lambda * (1 + fatigue_rate * mult_i * m_i)`` makes the novelty premium decay
  faster for viewers with more (expected cumulative) exposures, i.e. frequency fatigue.

This module is used only by the simulator and by ``validation/``; estimation code must
never import it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

from adlift.config import PROJECT_ROOT

GROUND_TRUTH_DIR = PROJECT_ROOT / "data" / "ground_truth"

SEGMENT_COLUMNS = ["device", "age_bucket", "is_new_viewer", "content_affinity", "is_heavy_viewer"]


@dataclass(frozen=True)
class ViewerParams:
    """Latent per-viewer outcome parameters (control arm)."""

    ad_frequency: np.ndarray  # expected impressions / week (m)
    p_click0: np.ndarray  # per-impression click probability
    q: np.ndarray  # P(conversion | click)
    d0: np.ndarray  # weekly direct (view-through) conversion probability


@dataclass
class GroundTruth:
    """Ground-truth effects for one simulated population."""

    tau_logit: np.ndarray  # (n_viewers, n_weeks) treatment effect on the click logit
    per_viewer: pd.DataFrame
    ate_by_week: pd.DataFrame
    ate_by_segment: pd.DataFrame
    calibration: dict[str, Any] = field(default_factory=dict)


def treated_rates(params: ViewerParams, tau: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Click and direct-conversion probabilities after adding ``tau`` on the logit scale."""
    p = expit(logit(params.p_click0) + tau)
    d = np.clip(params.d0 * np.exp(tau), 0.0, 0.99)
    return p, d


def weekly_conversion_prob(params: ViewerParams, tau: np.ndarray | float) -> np.ndarray:
    """Exact P(>=1 conversion in a week) given a logit-scale effect ``tau``."""
    p, d = treated_rates(params, tau)
    return 1.0 - np.exp(-params.ad_frequency * p * params.q) * (1.0 - d)


def relative_lift(params: ViewerParams, tau: np.ndarray) -> float:
    """Population relative lift in weekly conversion rate: mean(P1) / mean(P0) - 1."""
    return float(
        weekly_conversion_prob(params, tau).mean() / weekly_conversion_prob(params, 0.0).mean() - 1
    )


def heterogeneity_weight(viewers: pd.DataFrame, het: dict[str, Any]) -> np.ndarray:
    """Heterogeneity weight h(x): product of device/age/new/affinity weights, with overrides."""
    device = viewers["device"].astype(str)
    age = viewers["age_bucket"].astype(str)
    h = device.map(het["device"]).to_numpy(float)
    h = h * age.map(het["age"]).to_numpy(float)
    h = h * np.where(viewers["is_new_viewer"].to_numpy(bool), het["new_viewer"], 1.0)
    h = h * viewers["content_affinity"].astype(str).map(het["affinity"]).fillna(1.0).to_numpy(float)
    overrides = het["overrides"]
    h[((device == "desktop") & age.isin(["45-54", "55+"])).to_numpy()] = overrides["desktop_45plus"]
    h[((device == "ctv") & (age == "55+")).to_numpy()] = overrides["ctv_55plus"]
    return h


def decay_rates(
    ad_frequency: np.ndarray, is_heavy: np.ndarray, te_cfg: dict[str, Any]
) -> np.ndarray:
    """Viewer-specific novelty decay rate lambda_i (higher for frequent / heavy viewers)."""
    fat = te_cfg["fatigue"]
    mult = np.where(is_heavy, fat["heavy_viewer_multiplier"], 1.0)
    return te_cfg["novelty_lambda"] * (1.0 + fat["rate"] * mult * ad_frequency)


def tau_logit(h: np.ndarray, s0: float, s_inf: float, lam: np.ndarray, week: float) -> np.ndarray:
    """Logit-scale effect in ``week`` (1-indexed; ``np.inf`` gives the steady state)."""
    w = np.zeros_like(lam) if np.isinf(week) else np.exp(-lam * (week - 1))
    return h * (s_inf + (s0 - s_inf) * w)


def calibrate_scale(params: ViewerParams, h: np.ndarray, target: float) -> float:
    """Find scale s such that the population relative lift with tau = s*h equals ``target``."""
    return float(brentq(lambda s: relative_lift(params, s * h) - target, 0.0, 5.0, xtol=1e-12))


def _ate_rows(df: pd.DataFrame, horizons: list[str]) -> list[dict[str, float]]:
    rows = []
    for hz in horizons:
        p0, p1 = df[f"p0_{hz}"].mean(), df[f"p1_{hz}"].mean()
        rows.append(
            {
                "horizon": hz,
                "n": len(df),
                "p0": p0,
                "p1": p1,
                "ate_abs": p1 - p0,
                "lift_rel": p1 / p0 - 1,
            }
        )
    return rows


def build_ground_truth(
    viewers: pd.DataFrame, params: ViewerParams, te_cfg: dict[str, Any], n_weeks: int
) -> GroundTruth:
    """Calibrate effect scales and compute per-viewer, per-week, per-segment true effects.

    ``viewers`` must contain viewer_id, the segment columns and is_heavy_viewer.
    Absolute effects are on the probability of >=1 conversion (weekly, steady-state weekly,
    and over the full ``n_weeks`` test window).
    """
    h = heterogeneity_weight(viewers, te_cfg["heterogeneity"])
    lam = decay_rates(params.ad_frequency, viewers["is_heavy_viewer"].to_numpy(bool), te_cfg)
    s_inf = calibrate_scale(params, h, te_cfg["target_rel_lift_steady_state"])
    s0 = calibrate_scale(params, h, te_cfg["target_rel_lift_week1"])

    tau = np.column_stack([tau_logit(h, s0, s_inf, lam, t) for t in range(1, n_weeks + 1)])
    p0 = weekly_conversion_prob(params, 0.0)

    pv = pd.DataFrame({"viewer_id": viewers["viewer_id"].to_numpy(), "true_h": h})
    probs = {}
    no_conv1 = np.ones_like(p0)
    for t in range(1, n_weeks + 1):
        p1 = weekly_conversion_prob(params, tau[:, t - 1])
        no_conv1 *= 1 - p1
        probs[f"week_{t}"] = (p0, p1)
        pv[f"true_tau_logit_week{t}"] = tau[:, t - 1]
        pv[f"true_tau_week{t}"] = p1 - p0
    p1_inf = weekly_conversion_prob(params, h * s_inf)
    probs["steady_state"] = (p0, p1_inf)
    probs["total_4wk"] = (1 - (1 - p0) ** n_weeks, 1 - no_conv1)
    pv["true_p0_weekly"] = p0
    pv["true_tau_logit_inf"] = h * s_inf
    pv["true_tau_inf"] = p1_inf - p0
    pv["true_p0_total"] = probs["total_4wk"][0]
    pv["true_tau_total"] = probs["total_4wk"][1] - probs["total_4wk"][0]

    horizons = list(probs)
    wide = viewers[SEGMENT_COLUMNS].reset_index(drop=True).copy()
    wide["device_x_age"] = wide["device"].astype(str) + "|" + wide["age_bucket"].astype(str)
    for hz, (a, b) in probs.items():
        wide[f"p0_{hz}"], wide[f"p1_{hz}"] = a, b

    ate_by_week = pd.DataFrame(_ate_rows(wide, horizons))
    seg_rows = []
    for col in [*SEGMENT_COLUMNS, "device_x_age"]:
        for val, grp in wide.groupby(col, observed=True):
            for row in _ate_rows(grp, horizons):
                seg_rows.append({"segment": col, "value": str(val), **row})
    ate_by_segment = pd.DataFrame(seg_rows)

    calibration = {
        "scale_week1": s0,
        "scale_steady_state": s_inf,
        "target_rel_lift_week1": te_cfg["target_rel_lift_week1"],
        "target_rel_lift_steady_state": te_cfg["target_rel_lift_steady_state"],
        "achieved_rel_lift_week1": relative_lift(params, tau[:, 0]),
        "achieved_rel_lift_steady_state": relative_lift(params, h * s_inf),
    }
    calibration["ratio_metrics"] = true_ratio_effects(viewers, params, tau, te_cfg)
    return GroundTruth(tau, pv, ate_by_week, ate_by_segment, calibration)


def true_ratio_effects(
    viewers: pd.DataFrame, params: ViewerParams, tau: np.ndarray, te_cfg: dict[str, Any]
) -> dict[str, float]:
    """Impression-weighted true values of the ratio metrics over the test window.

    The estimand of a ratio-of-sums metric is E[sum numerator] / E[sum denominator] per arm.
    """
    m = params.ad_frequency
    ctr_c = float((m * params.p_click0).sum() / m.sum())
    p1 = expit(logit(params.p_click0)[:, None] + tau)  # (n, weeks) treated click probability
    ctr_t = float((m[:, None] * p1).sum() / (m.sum() * tau.shape[1]))
    skip_delta = viewers["device"].astype(str).map(te_cfg["skip_effect_by_device"]).fillna(0.0)
    skip_diff = float((m * skip_delta.to_numpy(float)).sum() / m.sum())
    return {
        "ctr_control": ctr_c,
        "ctr_treatment": ctr_t,
        "ctr_diff": ctr_t - ctr_c,
        "skip_rate_diff": skip_diff,
        "vtr_diff": -skip_diff,
        "negative_feedback_rel": float(te_cfg["negative_feedback_rel"]),
        "organic_minutes_rel": float(te_cfg["organic_minutes_rel"]),
    }


def write_ground_truth(gt: GroundTruth, out_dir: Path = GROUND_TRUTH_DIR) -> None:
    """Persist ground truth (never read by estimation code)."""
    import json

    out_dir.mkdir(parents=True, exist_ok=True)
    gt.per_viewer.to_parquet(out_dir / "viewer_true_tau.parquet", index=False)
    gt.ate_by_week.to_parquet(out_dir / "ate_by_week.parquet", index=False)
    gt.ate_by_segment.to_parquet(out_dir / "ate_by_segment.parquet", index=False)
    (out_dir / "calibration.json").write_text(json.dumps(gt.calibration, indent=2))
