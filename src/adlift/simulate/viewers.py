"""Viewer population + viewer-level AutoCreative experiment simulator (PRD §7.1).

Entry point: :func:`simulate_viewer_experiment`. Observable data (features, pre-period
covariates, viewer-week outcomes) and ground truth are returned separately; only the
pipeline writes ground truth, to ``data/ground_truth/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm

from adlift.simulate.ground_truth import (
    GroundTruth,
    ViewerParams,
    build_ground_truth,
    treated_rates,
)

OBSERVED_FEATURES = [
    "viewer_id",
    "device",
    "age_bucket",
    "is_new_viewer",
    "country",
    "content_affinity",
    "pre_watch_minutes",
    "pre_impressions",
    "pre_ad_clicks",
    "pre_converted",
    "ad_frequency",
    "is_heavy_viewer",
    "treatment",
]
OUTCOMES = [
    "impressions",
    "skips",
    "completed_views",
    "clicks",
    "conversions",
    "organic_minutes",
    "negative_feedback",
]


@dataclass
class ViewerSimulation:
    """Output of one simulation run."""

    viewers: pd.DataFrame  # viewer-level summary (features + pre-period + 4-week totals)
    panel: pd.DataFrame  # viewer-week panel
    truth: GroundTruth
    n_dropped_srm: int


def _splitmix64(x: np.ndarray) -> np.ndarray:
    """Vectorised SplitMix64 hash (uint64 arithmetic wraps by design)."""
    x = x.astype(np.uint64)
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def assign_treatment(viewer_id: np.ndarray, seed: int, treatment_share: float = 0.5) -> np.ndarray:
    """Deterministic hash-based assignment: 1 = AI creatives, 0 = human creatives."""
    h = _splitmix64(viewer_id.astype(np.uint64) ^ np.uint64(seed))
    u = (h >> np.uint64(11)).astype(np.float64) / float(2**53)
    return (u < treatment_share).astype(np.int8)


def _choice(rng: np.random.Generator, probs: dict[str, float], n: int) -> pd.Categorical:
    keys = list(probs)
    p = np.array([probs[k] for k in keys], dtype=float)
    return pd.Categorical.from_codes(rng.choice(len(keys), size=n, p=p / p.sum()), categories=keys)


def generate_population(
    n: int, cfg: dict[str, Any], rng: np.random.Generator
) -> tuple[pd.DataFrame, ViewerParams]:
    """Draw viewer features, latent outcome parameters and pre-period covariates."""
    f, b = cfg["features"], cfg["baseline"]
    pre_weeks = cfg["pre_period_weeks"]
    df = pd.DataFrame({"viewer_id": np.arange(n, dtype=np.int64)})
    df["device"] = _choice(rng, f["device"], n)
    df["age_bucket"] = _choice(rng, f["age_bucket"], n)
    df["is_new_viewer"] = rng.random(n) < f["is_new_viewer"]
    k = np.arange(1, f["n_countries"] + 1)
    zipf = 1.0 / k ** f["country_zipf_exponent"]
    df["country"] = _choice(rng, {f"C{i:02d}": w for i, w in zip(k, zipf, strict=True)}, n)
    df["content_affinity"] = _choice(rng, f["content_affinity"], n)

    # Engagement: latent watch rate drives ad frequency and heavy-viewer status.
    pw = f["pre_watch_minutes"]
    z = rng.standard_normal(n)
    watch_weekly = np.exp(pw["lognormal_mean"] + pw["lognormal_sigma"] * z) / pre_weeks
    median_weekly = np.exp(pw["lognormal_mean"]) / pre_weeks
    af = f["ad_frequency"]
    m = af["base_per_week"] * (watch_weekly / median_weekly) ** af["watch_minutes_elasticity"]
    df["ad_frequency"] = m
    df["is_heavy_viewer"] = z > norm.ppf(f["heavy_viewer_quantile"])

    # Latent per-viewer outcome propensities (not observed).
    dev = df["device"].astype(str)
    base_logit = logit(dev.map(b["ctr_by_device"]).to_numpy(float))
    p_click0 = expit(base_logit + f["click_propensity_sigma"] * rng.standard_normal(n))
    sq = f["conversion_propensity_sigma"]
    q = np.clip(
        b["conversion_given_click"] * np.exp(sq * rng.standard_normal(n) - sq**2 / 2), 0, 0.9
    )
    d0 = np.clip(b["direct_conversion_share"] * m * p_click0 * q, 0, 0.5)
    params = ViewerParams(ad_frequency=m, p_click0=p_click0, q=q, d0=d0)

    # Pre-period covariates; new viewers are observed for only part of the window.
    obs_weeks = np.where(
        df["is_new_viewer"], pre_weeks * f["new_viewer_observed_pre_share"], pre_weeks
    )
    df["pre_watch_minutes"] = watch_weekly * obs_weeks
    df["pre_impressions"] = rng.poisson(m * obs_weeks)
    df["pre_ad_clicks"] = rng.binomial(df["pre_impressions"].to_numpy(), p_click0)
    p_pre = 1 - np.exp(-m * p_click0 * q * obs_weeks) * (1 - d0) ** obs_weeks
    df["pre_converted"] = rng.random(n) < p_pre
    df["_watch_weekly"] = watch_weekly
    return df, params


def simulate_panel(
    df: pd.DataFrame,
    params: ViewerParams,
    tau: np.ndarray,
    cfg: dict[str, Any],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Simulate the viewer-week outcome panel given true logit effects ``tau`` (n x weeks)."""
    b, te = cfg["baseline"], cfg["treatment_effect"]
    n, n_weeks = len(df), tau.shape[1]
    treat = df["treatment"].to_numpy(np.int8)
    dev = df["device"].astype(str)
    skip_c = dev.map(b["skip_rate_by_device"]).to_numpy(float)
    vtr_c = dev.map(b["vtr_by_device"]).to_numpy(float)
    delta = dev.map(te["skip_effect_by_device"]).fillna(0.0).to_numpy(float) * treat
    skip_p, vtr_p = skip_c + delta, vtr_c - delta
    nf_rate = b["negative_feedback_per_1k"] / 1000 * (1 + te["negative_feedback_rel"] * treat)
    org_mult = 1 + te["organic_minutes_rel"] * treat
    sig = b["organic_minutes_weekly_noise_sigma"]
    watch = df["_watch_weekly"].to_numpy()

    frames = []
    for w in range(n_weeks):
        p_click, d = treated_rates(params, tau[:, w] * treat)
        imp = rng.poisson(params.ad_frequency)
        clicks = rng.binomial(imp, p_click)
        conv = rng.binomial(clicks, params.q) + (rng.random(n) < d)
        skips = rng.binomial(imp, skip_p)
        completed = rng.binomial(imp - skips, vtr_p / (1 - skip_p))
        organic = watch * org_mult * np.exp(sig * rng.standard_normal(n) - sig**2 / 2)
        neg_fb = rng.poisson(imp * nf_rate)
        frames.append(
            pd.DataFrame(
                {
                    "viewer_id": df["viewer_id"].to_numpy(),
                    "week": np.int8(w + 1),
                    "impressions": imp.astype(np.int32),
                    "skips": skips.astype(np.int32),
                    "completed_views": completed.astype(np.int32),
                    "clicks": clicks.astype(np.int32),
                    "conversions": conv.astype(np.int32),
                    "organic_minutes": organic.astype(np.float32),
                    "negative_feedback": neg_fb.astype(np.int32),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def summarize_viewers(df: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Viewer-level table: observed features + test-period totals + ``converted`` flag."""
    totals = panel.groupby("viewer_id", sort=True)[OUTCOMES].sum()
    out = df[OBSERVED_FEATURES].merge(totals, left_on="viewer_id", right_index=True, how="left")
    out["converted"] = out["conversions"] > 0
    return out


def simulate_viewer_experiment(
    sim_cfg: dict[str, Any], seed: int | None = None
) -> ViewerSimulation:
    """Run the full viewer experiment simulation from the ``sim_config`` dict.

    Independent RNG streams (population, SRM bug, outcomes) are spawned from the seed so
    toggling ``inject_srm`` does not change any other draw.
    """
    cfg = sim_cfg["viewers"]
    seed = sim_cfg["seed"] if seed is None else seed
    rng_pop, rng_srm, rng_out = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)
    )

    df, params = generate_population(cfg["n_viewers"], cfg, rng_pop)
    df["treatment"] = assign_treatment(
        df["viewer_id"].to_numpy(), seed, cfg["assignment"]["treatment_share"]
    )

    keep = np.ones(len(df), dtype=bool)
    if cfg["inject_srm"]:
        srm = cfg["srm"]
        hit = (df["treatment"].to_numpy() == 1) & (
            df["device"].astype(str).to_numpy() == srm["device"]
        )
        keep = ~(hit & (rng_srm.random(len(df)) < srm["drop_fraction"]))
    n_dropped = int((~keep).sum())
    df = df.loc[keep].reset_index(drop=True)
    params = ViewerParams(
        *(a[keep] for a in (params.ad_frequency, params.p_click0, params.q, params.d0))
    )

    truth = build_ground_truth(df, params, cfg["treatment_effect"], cfg["n_weeks"])
    panel = simulate_panel(df, params, truth.tau_logit, cfg, rng_out)
    return ViewerSimulation(summarize_viewers(df, panel), panel, truth, n_dropped)


def sanity_table(viewers: pd.DataFrame) -> pd.DataFrame:
    """Observed rates by device and arm: CTR, 4-week conversion, skip rate, VTR."""
    g = viewers.assign(arm=np.where(viewers["treatment"] == 1, "AI", "human")).groupby(
        ["device", "arm"], observed=True
    )
    s = g[["impressions", "clicks", "skips", "completed_views"]].sum()
    return pd.DataFrame(
        {
            "n_viewers": g.size(),
            "ctr": s["clicks"] / s["impressions"],
            "conversion_rate_4wk": g["converted"].mean(),
            "skip_rate": s["skips"] / s["impressions"],
            "vtr": s["completed_views"] / s["impressions"],
        }
    )
