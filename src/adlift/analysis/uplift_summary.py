"""'When is uplift modeling worth it?': contrast the simulated and Criteo results.

Every sentence is generated from the two result sections of ``uplift_results.json``; the
simulated section's validation block supplies the oracle comparison.
"""

from __future__ import annotations

from typing import Any


def _by_kind(rows: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    return next(r for r in rows if r.get("kind") == kind)


def uplift_worth_it(sim: dict[str, Any], criteo: dict[str, Any]) -> dict[str, Any]:
    """Structured comparison plus generated bullets and a rule of thumb."""
    # ---- simulated
    tc = sim["truth"]
    rows = tc["policy_rows"]
    oracle = _by_kind(rows, "oracle")["true_profit_per_viewer"]
    qb = sim["qini_bootstrap"]
    sb = qb["best_by_median"]
    s_best = sim["models"][sb]
    s_ate = sim["test_ate"]["abs_effect"]
    s = {
        "ate_abs": s_ate,
        "ate_rel": sim["test_ate"]["rel_effect"],
        "best_model": s_best["label"],
        "uplift_at_10_over_ate": s_best["uplift_at_k"][0]["uplift"] / s_ate,
        "qini_separable_from_random": qb["diff_vs_best"]["random"]["ci_low"] > 0,
        "rule_share_of_oracle": _by_kind(rows, "rule")["true_profit_per_viewer"] / oracle,
        "treat_all_share_of_oracle": next(r for r in rows if r["policy"] == "treat all")[
            "true_profit_per_viewer"
        ]
        / oracle,
        "ml_validation_share_of_oracle": _by_kind(rows, "model_top_validation")[
            "true_profit_per_viewer"
        ]
        / oracle,
        "ml_threshold_share_of_oracle": _by_kind(rows, "model_threshold")["true_profit_per_viewer"]
        / oracle,
        "true_tau_sd_over_ate": tc["models"][sb]["sd_tau_true"] / tc["true_ate_test"],
    }
    # ---- Criteo
    up = criteo["uplift"]
    cb = up["best_by_median"]
    c_best = up["models"][cb]
    c_ate = up["test_ate"]["abs_effect"]
    c = {
        "outcome": up["outcome"],
        "ate_abs": c_ate,
        "ate_rel": up["test_ate"]["rel_effect"],
        "best_model": c_best["label"],
        "uplift_at_10_over_ate": c_best["uplift_at_k"][0]["uplift"] / c_ate,
        "qini_separable_from_random": up["diff_vs_best"]["random"]["ci_low"] > 0,
        "qini_over_random_band": c_best["qini_coefficient"] / up["random"]["qini_ci"]["ci_high"],
    }
    sep = {True: "clearly above", False: "not separable from"}
    bullets = [
        f"Simulated AutoCreative: average effect {100 * s['ate_abs']:.2f} pp "
        f"({s['ate_rel']:+.1%}); the best learner ({s['best_model']}) reaches uplift@10% = "
        f"{s['uplift_at_10_over_ate']:.1f}x the average effect and its held-out Qini is "
        f"{sep[s['qini_separable_from_random']]} the random band. The heterogeneity that "
        f"matters is a whole segment ({_by_kind(rows, 'rule')['policy']}), so that rule earns "
        f"{s['rule_share_of_oracle']:.0%} of the oracle profit vs "
        f"{s['ml_validation_share_of_oracle']:.0%} for validation-tuned ML targeting and "
        f"{s['treat_all_share_of_oracle']:.0%} for treating everyone.",
        f"Criteo ({c['outcome']}): average effect {100 * c['ate_abs']:.2f} pp "
        f"({c['ate_rel']:+.0%}); {c['best_model']} reaches uplift@10% = "
        f"{c['uplift_at_10_over_ate']:.1f}x the average effect and a Qini "
        f"{sep[c['qini_separable_from_random']]} random ({c['qini_over_random_band']:.0f}x the "
        "top of the random band). Uplift is concentrated in a small share of users that no "
        "simple rule on anonymized features could find, so model-based targeting pays.",
    ]
    rule = (
        "Uplift modeling is worth it when (1) the held-out Qini clears the random band by a wide "
        "margin and uplift@k is several times the average effect, and (2) that heterogeneity is "
        "not already captured by a simple, explainable segment rule. Otherwise launch with the "
        "rule and keep the models for monitoring."
    )
    return {"simulated": s, "criteo": c, "bullets": bullets, "rule_of_thumb": rule}
