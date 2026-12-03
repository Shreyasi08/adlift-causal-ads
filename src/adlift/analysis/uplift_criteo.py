"""M5b: Criteo Uplift dataset: ATE, exposure (ITT vs exposed), uplift models.

Caveats carried into every output: features are anonymized (segments cannot be named), and
the treatment is *eligibility for ad exposure* in an incrementality test, not an AI
creative. This is a separate ad-incrementality case study applying the M5a methods.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from adlift.data.criteo import FEATURES, stratified_sample
from adlift.stats.ab_test import welch_test
from adlift.uplift.evaluation import binned_effects, qini_bootstrap, uplift_at_k, uplift_curve
from adlift.uplift.learners import make_learner

CAVEATS = [
    "Features f0-f11 are anonymized, so segments and drivers cannot be given business names.",
    "Treatment is randomized eligibility for ad exposure in Criteo incrementality tests, "
    "not an AI-generated creative; results do not transfer numerically to AutoCreative.",
    "The dataset pools several incrementality tests; the ~85/15 split is by design, so "
    "difference-in-means is unbiased but the control arm is small.",
]


def ate_table(df: pd.DataFrame, outcomes: list[str], alpha: float) -> list[dict[str, Any]]:
    """Intention-to-treat effect (by randomized assignment) for each outcome."""
    t = df["treatment"].to_numpy() == 1
    rows = []
    for o in outcomes:
        y = df[o].to_numpy(np.float64)
        rows.append(welch_test(y[t], y[~t], o, alpha).to_dict())
    return rows


def exposure_analysis(df: pd.DataFrame, outcomes: list[str], alpha: float) -> dict[str, Any]:
    """ITT vs effect on the exposed.

    Only treated users can be exposed (one-sided non-compliance), so assignment is an
    instrument for exposure and the Wald ratio ITT / P(exposed | treated) estimates the
    average effect on users who would be exposed (= effect of treatment on the treated).
    The naive exposed-vs-control comparison is biased: exposed users are selected (more
    active), which the IV estimate avoids.
    """
    t = df["treatment"].to_numpy() == 1
    e = df["exposure"].to_numpy() == 1
    comp = float(e[t].mean())
    q = stats.norm.ppf(1 - alpha / 2)
    out: dict[str, Any] = {
        "share_treated": float(t.mean()),
        "p_exposed_given_treated": comp,
        "p_exposed_given_control": float(e[~t].mean()),
        "outcomes": {},
    }
    for o in outcomes:
        y = df[o].to_numpy(np.float64)
        itt = welch_test(y[t], y[~t], o, alpha)
        wald = itt.abs_effect / comp
        se_w = itt.se / comp  # compliance is estimated on ~12M users; its noise is negligible
        naive = welch_test(y[t & e], y[~t], o, alpha)
        unexposed = welch_test(y[t & ~e], y[~t], o, alpha)
        out["outcomes"][o] = {
            "itt_abs": itt.abs_effect,
            "itt_ci": [itt.ci_low, itt.ci_high],
            "itt_rel": itt.rel_effect,
            "exposed_effect_iv_abs": wald,
            "exposed_effect_iv_ci": [wald - q * se_w, wald + q * se_w],
            "naive_exposed_vs_control_abs": naive.abs_effect,
            "naive_exposed_vs_control_ci": [naive.ci_low, naive.ci_high],
            "treated_unexposed_vs_control_abs": unexposed.abs_effect,
            "treated_unexposed_vs_control_ci": [unexposed.ci_low, unexposed.ci_high],
            "control_rate": itt.control_mean,
            "exposed_rate": float(y[t & e].mean()),
            "treated_unexposed_rate": float(y[t & ~e].mean()),
        }
    return out


def run_uplift_criteo(
    df: pd.DataFrame, acfg: dict[str, Any], learners: list[str]
) -> dict[str, Any]:
    """ATE + exposure on the full data; uplift learners on a stratified sample."""
    ccfg, ucfg, alpha = acfg["uplift"]["criteo"], acfg["uplift"], acfg["alpha"]
    outcomes = ["visit", "conversion"]
    res: dict[str, Any] = {
        "n_rows": len(df),
        "caveats": CAVEATS,
        "ate": ate_table(df, outcomes, alpha),
        "exposure": exposure_analysis(df, outcomes, alpha),
    }

    # Disjoint train / held-out samples, both stratified (treatment x visit x conversion).
    df_id = df.assign(_row=np.arange(len(df)))
    train = stratified_sample(df_id, ccfg["sample_fraction"], ccfg["seed"])
    tr_ids = train.pop("_row").to_numpy()
    rest = df_id.loc[~np.isin(df_id["_row"].to_numpy(), tr_ids)]
    frac_rest = ccfg["test_fraction"] * len(df) / len(rest)
    test = stratified_sample(rest, frac_rest, ccfg["seed"] + 1).drop(columns="_row")

    out_name = ccfg["outcome"]
    Xtr, Xte = train[FEATURES].to_numpy(np.float32), test[FEATURES].to_numpy(np.float32)
    ytr, yte = train[out_name].to_numpy(float), test[out_name].to_numpy(float)
    ttr, tte = train["treatment"].to_numpy(), test["treatment"].to_numpy()
    mcfg = {**ucfg, "lgbm": ccfg.get("lgbm", ucfg["lgbm"])}

    scores, models = {}, {}
    for name in learners:
        t0 = time.perf_counter()
        m = make_learner(name, mcfg, ccfg["seed"]).fit(Xtr, ttr, ytr)
        scores[name] = m.predict(Xte)
        models[name] = {"label": m.name, "fit_seconds": time.perf_counter() - t0}
        print(f"  Criteo {m.name}: {models[name]['fit_seconds']:.0f}s", flush=True)
    rng = np.random.default_rng(ccfg["seed"] + 2)
    scores_boot = {**scores, "random": rng.random(len(yte))}
    qb = qini_bootstrap(
        yte, tte, scores_boot, ucfg["qini_n_boot"], ccfg["seed"] + 3, ucfg["n_curve_points"], alpha
    )
    for name, tau in scores.items():
        c = uplift_curve(yte, tte, tau, ucfg["n_curve_points"])
        y_conv = test["conversion"].to_numpy(float)
        c_conv = uplift_curve(y_conv, tte, tau, ucfg["n_curve_points"])
        models[name].update(
            {
                "qini_coefficient": c["qini_coefficient"],
                "qini_ci": qb["models"][name],
                "uplift_coefficient": c["uplift_coefficient"],
                "auuc": c["auuc"],
                "qini_coefficient_conversion": c_conv["qini_coefficient"],
                "uplift_at_k": [uplift_at_k(yte, tte, tau, k, alpha) for k in ucfg["top_k"]],
                "binned": binned_effects(yte, tte, tau, 10),
                "tau_hat_mean": float(tau.mean()),
                "tau_hat_sd": float(tau.std()),
                "curve": {k: c[k].tolist() for k in ("fraction", "uplift", "qini")},
            }
        )
    rand = uplift_curve(yte, tte, scores_boot["random"], ucfg["n_curve_points"])
    res["uplift"] = {
        "outcome": out_name,
        "n_train": len(train),
        "n_test": len(test),
        "train_treated_share": float(ttr.mean()),
        "learners": learners,
        "learner_selection": "two highest validation-set Qini coefficients in M5a (simulated data)",
        "models": models,
        "random": {
            "qini_coefficient": rand["qini_coefficient"],
            "qini_ci": qb["models"]["random"],
            "auuc": rand["auuc"],
        },
        "diff_vs_best": qb["diff_vs_best"],
        "best_by_median": qb["best_by_median"],
        "test_ate": welch_test(yte[tte == 1], yte[tte == 0], out_name, alpha).to_dict(),
    }
    return res
