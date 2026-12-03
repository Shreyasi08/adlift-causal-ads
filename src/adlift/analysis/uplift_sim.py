"""M5a: CATE models on the simulated viewer experiment (observable data only).

Estimand: per-viewer CATE on 4-week conversion, tau(x) = P(converted | x, AI) -
P(converted | x, human), in absolute probability. Models train on a stratified subsample
and are evaluated on a disjoint held-out sample. True effects are attached afterwards by
``validation.recovery`` (this module never reads them).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from adlift.economics import ai_cost_per_1k_impressions
from adlift.stats.ab_test import welch_test
from adlift.uplift.evaluation import binned_effects, qini_bootstrap, uplift_at_k, uplift_curve
from adlift.uplift.learners import feature_matrix, make_learner
from adlift.uplift.policy import (
    estimated_policy_profit,
    profit_curve,
    threshold_policy,
    top_fraction_policy,
)

LEARNER_ORDER = ["s", "t", "x", "causal_forest"]


def stratified_sample(
    df: pd.DataFrame, n: int, by: list[str], rng: np.random.Generator
) -> pd.Index:
    """Index of a proportional stratified random sample of ``n`` rows."""
    frac = n / len(df)
    keys = df[by].astype(str).agg("|".join, axis=1) if len(by) > 1 else df[by[0]].astype(str)
    picked = []
    for _, idx in df.groupby(keys.to_numpy(), observed=True).indices.items():
        m = int(round(frac * len(idx)))
        picked.append(df.index[rng.choice(idx, size=min(m, len(idx)), replace=False)])
    return pd.Index(np.concatenate(picked))


def train_val_test_split_viewers(
    viewers: pd.DataFrame, ucfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Disjoint stratified train, validation and test samples.

    Validation is used for every choice (best learner, targeting fraction); test is touched
    only to report the chosen model and policy.
    """
    rng = np.random.default_rng(ucfg["seed"])
    tr_idx = stratified_sample(viewers, ucfg["train_n"], ucfg["stratify_by"], rng)
    rest = viewers.drop(index=tr_idx)
    te_idx = stratified_sample(rest, ucfg["test_n"], ucfg["stratify_by"], rng)
    rest = rest.drop(index=te_idx)
    va_idx = stratified_sample(rest, min(ucfg["val_n"], len(rest)), ucfg["stratify_by"], rng)
    return viewers.loc[tr_idx], viewers.loc[va_idx], viewers.loc[te_idx]


def value_per_converter(viewers: pd.DataFrame, econ: dict[str, Any]) -> float:
    """Revenue of one incremental 4-week converter: revenue per conversion times the control
    arm's conversions per converter (the CATE is on P(converted), revenue is per conversion)."""
    c = viewers.loc[(viewers["treatment"] == 0) & viewers["converted"], "conversions"]
    return float(econ["revenue_per_conversion"] * c.mean())


def ai_cost(viewers: pd.DataFrame, ucfg: dict[str, Any], econ: dict[str, Any], weeks: int):
    """Per-viewer AI cost over the test window from *pre-treatment* expected impressions."""
    imps = viewers[ucfg["impressions_per_week_column"]].to_numpy(float) * weeks
    return imps * ai_cost_per_1k_impressions(econ) / 1000


def segment_table(
    test: pd.DataFrame, tau_hats: dict[str, np.ndarray], cols: list[str], alpha: float
) -> list[dict[str, Any]]:
    """Per segment: observed difference in means on the test set and mean tau_hat per model."""
    key = test[cols].astype(str).agg(" | ".join, axis=1).to_numpy()
    y = test["converted"].to_numpy(float)
    t = test["treatment"].to_numpy() == 1
    rows = []
    for seg in sorted(np.unique(key)):
        m = key == seg
        e = welch_test(y[m & t], y[m & ~t], alpha=alpha)
        rows.append(
            {
                "segment": seg,
                "n": int(m.sum()),
                "observed": e.abs_effect,
                "observed_ci_low": e.ci_low,
                "observed_ci_high": e.ci_high,
                **{f"tau_hat_{k}": float(v[m].mean()) for k, v in tau_hats.items()},
            }
        )
    return rows


def shap_importance(
    X: np.ndarray, tau_hat: np.ndarray, names: list[str], categorical: list[str], n: int, seed: int
) -> list[dict[str, Any]]:
    """Mean |SHAP| of a LightGBM surrogate fitted to tau_hat, aggregated to original features.

    The surrogate explains *what the CATE model learned*, uniformly for any learner.
    """
    import shap
    from lightgbm import LGBMRegressor

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(n, len(X)), replace=False)
    sur = LGBMRegressor(n_estimators=300, num_leaves=31, learning_rate=0.05, verbose=-1)
    sur.fit(X, tau_hat)
    r2 = float(1 - np.var(tau_hat - sur.predict(X)) / np.var(tau_hat))
    sv = np.abs(shap.TreeExplainer(sur).shap_values(X[idx])).mean(axis=0)
    agg: dict[str, float] = {}
    for name, v in zip(names, sv, strict=True):
        base = next((c for c in categorical if name.startswith(c + "_")), name)
        agg[base] = agg.get(base, 0.0) + float(v)
    tot = sum(agg.values())
    return [
        {"feature": k, "mean_abs_shap": v, "share": v / tot, "surrogate_r2": r2}
        for k, v in sorted(agg.items(), key=lambda kv: -kv[1])
    ]


def run_uplift_sim(viewers: pd.DataFrame, acfg: dict[str, Any], n_weeks: int) -> dict[str, Any]:
    """Train all learners, evaluate on held-out viewers, build segment and policy tables."""
    ucfg, alpha, econ = acfg["uplift"], acfg["alpha"], acfg["economics"]
    cat, num = ucfg["categorical_features"], ucfg["numeric_features"]
    train, val, test = train_val_test_split_viewers(viewers, ucfg)
    Xtr, names = feature_matrix(train, cat, num)
    Xva, _ = feature_matrix(val, cat, num)
    Xte, _ = feature_matrix(test, cat, num)
    yva = val[ucfg["outcome"]].to_numpy(float)
    tva = val["treatment"].to_numpy()
    ytr = train[ucfg["outcome"]].to_numpy(float)
    ttr = train["treatment"].to_numpy()
    yte = test[ucfg["outcome"]].to_numpy(float)
    tte = test["treatment"].to_numpy()

    tau_hats, tau_val, models, timing = {}, {}, {}, {}
    for name in [n for n in LEARNER_ORDER if n in ucfg["learners"]]:
        t0 = time.perf_counter()
        m = make_learner(name, ucfg, ucfg["seed"]).fit(Xtr, ttr, ytr)
        tau_hats[name] = m.predict(Xte)
        tau_val[name] = m.predict(Xva)
        models[name], timing[name] = m, time.perf_counter() - t0
        print(f"  {m.name}: {timing[name]:.0f}s", flush=True)

    ate = welch_test(yte[tte == 1], yte[tte == 0], "converted", alpha).to_dict()
    evals = {}
    for name, tau in tau_hats.items():
        c = uplift_curve(yte, tte, tau, ucfg["n_curve_points"])
        evals[name] = {
            "label": models[name].name,
            "fit_seconds": timing[name],
            "qini_coefficient": c["qini_coefficient"],
            "validation_qini_coefficient": uplift_curve(
                yva, tva, tau_val[name], ucfg["n_curve_points"]
            )["qini_coefficient"],
            "uplift_coefficient": c["uplift_coefficient"],
            "auuc": c["auuc"],
            "uplift_at_k": [uplift_at_k(yte, tte, tau, k, alpha) for k in ucfg["top_k"]],
            "binned": binned_effects(yte, tte, tau, 10),
            "tau_hat_mean": float(tau.mean()),
            "tau_hat_sd": float(tau.std()),
            "share_negative": float((tau < 0).mean()),
            "curve": {k: c[k].tolist() for k in ("fraction", "uplift", "qini")},
        }
    # Random scores go through the same paired bootstrap: their spread is the noise band a
    # model's Qini must clear, and "best minus random" tests better-than-random directly.
    random_scores = np.random.default_rng(ucfg["seed"] + 2).random(len(yte))
    rand = uplift_curve(yte, tte, random_scores, ucfg["n_curve_points"])
    qboot = qini_bootstrap(
        yte,
        tte,
        {**tau_hats, "random": random_scores},
        ucfg["qini_n_boot"],
        ucfg["seed"] + 1,
        ucfg["n_curve_points"],
        alpha,
    )
    for name in evals:
        evals[name]["qini_ci"] = qboot["models"][name]
    best = max(evals, key=lambda k: evals[k]["validation_qini_coefficient"])

    segs = {
        " x ".join(cols): segment_table(test, tau_hats, cols, alpha)
        for cols in ucfg["segment_tables"]
    }
    importance = {
        "shap_surrogate": shap_importance(
            Xte, tau_hats[best], names, cat, ucfg["shap_n"], ucfg["seed"]
        )
    }
    if "causal_forest" in models:
        fi = models["causal_forest"].feature_importances_
        agg: dict[str, float] = {}
        for nm, v in zip(names, fi, strict=True):
            base = next((c for c in cat if nm.startswith(c + "_")), nm)
            agg[base] = agg.get(base, 0.0) + float(v)
        importance["causal_forest_split_importance"] = [
            {"feature": k, "importance": v} for k, v in sorted(agg.items(), key=lambda kv: -kv[1])
        ]

    # ---- policies (estimated on held-out experimental data)
    value = value_per_converter(viewers, econ)
    cost = ai_cost(test, ucfg, econ, n_weeks)
    fr = np.linspace(0, 1, ucfg["n_curve_points"] + 1)
    curves = {
        k: {
            kk: np.asarray(vv).tolist()
            for kk, vv in profit_curve(tau, value, cost, fr, yte, tte).items()
        }
        for k, tau in tau_hats.items()
    }
    # Fraction for the top-f policy: chosen on validation, evaluated on test. The version
    # chosen on test is kept as a cautionary example of the winner's curse.
    val_curve = profit_curve(tau_val[best], value, ai_cost(val, ucfg, econ, n_weeks), fr, yva, tva)
    f_val = float(fr[int(np.argmax(val_curve["estimated_profit"]))])
    f_test = float(fr[int(np.argmax(curves[best]["estimated_profit"]))])
    excl = np.zeros(len(test), bool)
    for col, levels in ucfg["rule_exclude"].items():
        excl |= test[col].astype(str).isin(levels).to_numpy()
    rule_name = "all except " + ", ".join(
        f"{c}={'/'.join(v)}" for c, v in ucfg["rule_exclude"].items()
    )
    bl = evals[best]["label"]
    spec = [
        ("treat none", "baseline", np.zeros(len(test), bool)),
        ("treat all", "baseline", np.ones(len(test), bool)),
        (f"rule: {rule_name}", "rule", ~excl),
        (
            f"model ({bl}): treat if tau_hat x value > cost",
            "model_threshold",
            threshold_policy(tau_hats[best], value, cost),
        ),
        (
            f"model ({bl}): top {f_val:.0%} (fraction chosen on validation)",
            "model_top_validation",
            top_fraction_policy(tau_hats[best], f_val),
        ),
        (
            f"model ({bl}): top {f_test:.0%} (CAUTIONARY: fraction chosen on test, winner's curse)",
            "model_top_test_cautionary",
            top_fraction_policy(tau_hats[best], f_test),
        ),
    ]
    policies = {name: pi for name, _, pi in spec}
    policy_rows = [
        {"policy": name, "kind": kind, **estimated_policy_profit(pi, yte, tte, value, cost)}
        for name, kind, pi in spec
    ]
    return {
        "estimand": "CATE on P(converted within 4 weeks), absolute probability",
        "n_train": len(train),
        "n_validation": len(val),
        "n_test": len(test),
        "n_features": Xtr.shape[1],
        "feature_names": names,
        "test_ate": ate,
        "models": evals,
        "random": {
            "qini_coefficient": rand["qini_coefficient"],
            "qini_ci": qboot["models"]["random"],
            "auuc": rand["auuc"],
        },
        "best_model": best,
        "qini_bootstrap": {k: v for k, v in qboot.items() if k != "models"},
        "best_model_selection": "highest Qini coefficient on the validation set",
        "segments": segs,
        "importance": importance,
        "policy": {
            "value_per_incremental_converter": value,
            "mean_ai_cost_per_viewer": float(cost.mean()),
            "break_even_tau_mean": float(cost.mean() / value),
            "profit_curves": curves,
            "best_fraction_validation": f_val,
            "best_fraction_test_cautionary": f_test,
            "validation_profit_curve": {k: np.asarray(v).tolist() for k, v in val_curve.items()},
            "rows": policy_rows,
            "note": "Profit is per population viewer over the 4-week window, relative to "
            "treating no one; estimated on held-out test data. Learner and top-f fraction are "
            "chosen on a separate validation set. The 'CAUTIONARY' policy picks its fraction "
            "on the test data itself, so its estimated profit is inflated (winner's curse).",
        },
        "_test": test[["viewer_id", "device", "age_bucket", "is_new_viewer"]].reset_index(
            drop=True
        ),
        "_tau_hats": tau_hats,
        "_policies": policies,
        "_cost": cost,
        "_y": yte,
        "_t": tte,
    }
