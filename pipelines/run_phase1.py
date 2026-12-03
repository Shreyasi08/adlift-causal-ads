"""Phase 1 analysis pipeline.

M3: viewer A/B test       -> outputs/viewer_ab_results.json + reports/figures/m3_*.png
M4: novelty & fatigue     -> outputs/novelty_results.json   + reports/figures/m4_*.png
M5a: uplift (simulated)   -> outputs/uplift_results.json["simulated"] + reports/figures/m5_*.png
M5b: uplift (Criteo)      -> outputs/uplift_results.json["criteo"] + reports/figures/m5_criteo_*

Usage: python pipelines/run_phase1.py [--step m3|m4|m5a|m5b|all] [--skip-coverage]
  --skip-coverage  reuse the coverage study from the existing results JSON (saves ~2 min)
"""

from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np
import pandas as pd

from adlift.analysis.novelty import decay_curve, run_novelty, strip_private
from adlift.analysis.uplift_criteo import run_uplift_criteo
from adlift.analysis.uplift_sim import run_uplift_sim
from adlift.analysis.uplift_summary import uplift_worth_it
from adlift.analysis.viewer_ab import key_results_table, run_viewer_ab, srm_checks
from adlift.config import load_config
from adlift.data.criteo import criteo_source, load_criteo
from adlift.data.io import OUTPUTS_DIR, load_viewer_data, write_json
from adlift.simulate.viewers import simulate_viewer_experiment
from adlift.validation.recovery import (
    coverage_study,
    load_true_cate,
    load_true_decay,
    load_true_effects,
    novelty_truth_check,
    truth_check,
    uplift_truth_check,
)
from adlift.viz.plots import (
    coverage_plot,
    exposure_plot,
    lambda_sensitivity_plot,
    segment_decay_plot,
    segment_forest_plot,
    segment_guardrail_plot,
    tau_inf_histogram,
    variance_reduction_plot,
    weekly_decay_plot,
)
from adlift.viz.style import save_figure
from adlift.viz.uplift_plots import (
    calibration_plot,
    exposure_effects_plot,
    importance_plot,
    policy_comparison_plot,
    profit_curve_plot,
    qini_plot,
    segment_cate_plot,
)

RESULTS = OUTPUTS_DIR / "viewer_ab_results.json"
NOVELTY_RESULTS = OUTPUTS_DIR / "novelty_results.json"
UPLIFT_RESULTS = OUTPUTS_DIR / "uplift_results.json"


def _update_uplift_json(key: str, value: dict) -> None:
    """Write one section of the shared uplift results file, keeping the others, and refresh
    the 'when is uplift worth it' summary whenever both sections are present."""
    data = json.loads(UPLIFT_RESULTS.read_text()) if UPLIFT_RESULTS.exists() else {}
    data[key] = json.loads(json.dumps(value, default=float))
    if "simulated" in data and "criteo" in data:
        data["summary"] = uplift_worth_it(data["simulated"], data["criteo"])
    write_json(data, UPLIFT_RESULTS)


def srm_interpretation(srm: dict) -> str:
    """Plain-language SRM verdict generated from the test results (no hand-typed numbers)."""
    o, a = srm["overall"], srm["alpha"]
    failing = [d for d in srm["by_device"] if not d["passed"]]
    overall = (
        f"The overall SRM check FAILS (p = {o['p_value']:.1e} < {a})"
        if not o["passed"]
        else f"The overall SRM check passes (p = {o['p_value']:.3f} >= {a})"
    )
    if not failing:
        return overall + "; no device shows a mismatch."
    src = ", ".join(
        f"{d['device']} (p = {d['p_value']:.1e}, treated share {d['treatment_share']:.3f})"
        for d in failing
    )
    return f"{overall}; the per-device check pinpoints the source: {src}."


def _guardrail_title(seg: dict) -> str:
    """Data-driven title for the segment guardrail chart."""
    rows = {(r["device"], r["guardrail"]): r for r in seg["rows"]}
    if not seg["confirmed_breaches"]:
        return "No device breaches a guardrail"
    parts = []
    for b in seg["confirmed_breaches"]:
        dev, g = b.split(":")
        r = rows[(dev, g)]
        unit = " pp" if r["scale"] == "absolute" else "%"
        parts.append(
            f"{dev.upper() if dev == 'ctv' else dev} {g.replace('_', ' ')} "
            f"{r['estimate'] * 100:+.1f}{unit} vs {r['threshold'] * 100:+.0f}{unit} threshold"
        )
    return "Confirmed guardrail breach: " + "; ".join(parts)


def run_m3(skip_coverage: bool = False) -> dict:
    """Run the M3 analysis, validation and figures; write the results JSON."""
    acfg, scfg = load_config("analysis_config"), load_config("sim_config")
    viewers, _ = load_viewer_data()

    t0 = time.perf_counter()
    res = run_viewer_ab(viewers, acfg)
    if "halted" in res:
        write_json(res, RESULTS)
        raise SystemExit(res["halted"])
    print(f"M3 analysis on {len(viewers):,} viewers: {time.perf_counter() - t0:.1f}s")

    # SRM demonstration: same simulator with the logging bug switched on.
    demo_cfg = copy.deepcopy(scfg)
    demo_cfg["viewers"]["n_viewers"] = acfg["viewer_ab"]["srm_demo_n_viewers"]
    demo_cfg["viewers"]["inject_srm"] = True
    demo = simulate_viewer_experiment(demo_cfg)
    demo_srm = srm_checks(demo.viewers, acfg)
    res["srm_demo_inject_srm"] = {
        "n_viewers_simulated": demo_cfg["viewers"]["n_viewers"],
        "n_dropped": demo.n_dropped_srm,
        **demo_srm,
        "interpretation": srm_interpretation(demo_srm),
    }

    # Ground-truth validation (validation/ is the only code that reads ground truth).
    truth = load_true_effects()
    res["truth"] = truth
    res["truth_check"] = truth_check(res, truth)

    rr = scfg["viewers"]["robustness_replications"]
    if skip_coverage and RESULTS.exists():
        res["coverage"] = json.loads(RESULTS.read_text())["coverage"]
        print("Coverage: reused from existing results")
    else:
        t1 = time.perf_counter()
        summary, _ = coverage_study(
            scfg, acfg, rr["n_sims"], rr["n_viewers"], rr["seed"], progress=True
        )
        res["coverage"] = {
            "n_sims": rr["n_sims"],
            "n_viewers": rr["n_viewers"],
            "seed": rr["seed"],
            "summary": summary.to_dict(orient="records"),
        }
        print(f"Coverage study: {time.perf_counter() - t1:.1f}s")

    ps = res["practical_significance"]
    save_figure(
        segment_forest_plot(
            res["primary"] | {"p_value": res["primary"]["p_value"]},
            res["segments"]["rows"],
            ps["min_practical_lift"],
            ps["break_even_lift"],
        ),
        "m3_segment_forest",
    )
    save_figure(variance_reduction_plot(res["variance_reduction"]), "m3_variance_reduction")
    save_figure(
        segment_guardrail_plot(
            res["segment_guardrails"], _guardrail_title(res["segment_guardrails"])
        ),
        "m3_segment_guardrails",
    )
    save_figure(coverage_plot(pd.DataFrame(res["coverage"]["summary"])), "m3_coverage")

    res["key_results"] = key_results_table(res).to_dict(orient="records")
    write_json(res, RESULTS)
    return res


def _print_summary(res: dict) -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\n== Key results ==")
    kr = pd.DataFrame(res["key_results"])
    print(
        kr[
            [
                "metric",
                "method",
                "control",
                "treatment",
                "rel_effect",
                "rel_ci_low",
                "rel_ci_high",
                "p_value",
                "holm_p_value",
            ]
        ].to_string(index=False)
    )
    print("\n== Guardrails (non-inferiority, Holm) ==")
    g = pd.DataFrame(res["guardrails"]["rows"])
    print(
        g[
            [
                "guardrail",
                "scale",
                "estimate",
                "ci_low",
                "ci_high",
                "threshold",
                "worst_case_bound",
                "holm_p_value",
                "passed",
            ]
        ].to_string(index=False)
    )
    print("\n== Coverage ==")
    c = pd.DataFrame(res["coverage"]["summary"])
    print(
        c[
            [
                "metric",
                "method",
                "coverage",
                "coverage_ci_low",
                "coverage_ci_high",
                "empirical_sd_of_estimate",
                "mean_reported_se",
            ]
        ].to_string(index=False)
    )
    print(f"\nPractical significance: {res['practical_significance']['verdict']}")
    print(f"Wrote {RESULTS}")


def _fit_band(boot: pd.DataFrame, n_weeks: int, alpha: float) -> dict[str, np.ndarray]:
    """Pointwise percentile band of the bootstrap decay curves on a weekly grid."""
    grid = np.linspace(1, n_weeks, 8 * (n_weeks - 1) + 1)
    curves = decay_curve(
        grid[None, :],
        boot["tau_inf"].to_numpy()[:, None],
        boot["tau_0"].to_numpy()[:, None],
        boot["lambda"].to_numpy()[:, None],
    )
    lo, hi = np.percentile(curves, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return {"weeks": grid, "low": lo, "high": hi}


def run_m4() -> dict:
    """Run the M4 novelty/fatigue analysis, truth comparison and figures; write the JSON."""
    acfg = load_config("analysis_config")
    ncfg = acfg["novelty"]
    viewers, panel = load_viewer_data()
    t0 = time.perf_counter()
    res = run_novelty(viewers, panel, acfg)
    print(f"M4 analysis on {len(viewers):,} viewers: {time.perf_counter() - t0:.1f}s")

    truth = load_true_decay(ncfg["segment_column"], ncfg["segments"])
    res["truth"] = truth
    res["truth_check"] = novelty_truth_check(res, truth)

    d, o = res["decision"], res["overall"]
    be, mpl = d["break_even_lift"], d["min_practical_lift"]
    f = o["fit"]
    half_pp = 50 * np.mean([w["rel_ci_high"] - w["rel_ci_low"] for w in o["weekly"]])
    save_figure(
        weekly_decay_plot(
            o["weekly"],
            f,
            _fit_band(o["_boot"], ncfg["extrapolate_weeks"], acfg["alpha"]),
            truth["overall"]["weekly"],
            truth["overall"]["steady_state"],
            be,
            mpl,
            f"Weekly lifts are noisy (95% CI ±{half_pp:.1f} pp): fitted steady state "
            f"{f['tau_inf']:+.1%} vs true {truth['overall']['steady_state']:+.1%}",
        ),
        "m4_weekly_lift",
    )
    save_figure(
        tau_inf_histogram(
            o["_boot"]["tau_inf"].to_numpy(),
            be,
            mpl,
            truth["overall"]["steady_state"],
            {
                "break_even": d["p_tau_inf_gt_break_even"],
                "min_practical": d["p_tau_inf_gt_min_practical"],
            },
        ),
        "m4_tau_inf_bootstrap",
    )
    save_figure(exposure_plot(res["exposure"]), "m4_exposure")
    tc = res["truth_check"]
    panels = {"pooled": o["lambda_sensitivity"]} | {
        k: s["lambda_sensitivity"] for k, s in res["segments"].items()
    }
    true_lam = {"pooled": tc["lambda"]["true_lambda"]["anchored"]} | {
        k: v["true_lambda"]["anchored"] for k, v in tc["segments"].items()
    }
    true_ss = {"pooled": truth["overall"]["steady_state"]} | {
        k: v["steady_state"] for k, v in truth["segments"].items()
    }
    save_figure(
        lambda_sensitivity_plot(panels, true_lam, true_ss, f["lambda"], be, mpl),
        "m4_lambda_sensitivity",
    )
    save_figure(segment_decay_plot(res["segments"], truth["segments"], be, mpl), "m4_segment_decay")
    out = strip_private(res)
    write_json(out, NOVELTY_RESULTS)
    return out


def _print_m4_summary(res: dict) -> None:
    pd.set_option("display.width", 200)
    tc = res["truth_check"]
    print("\n== Steady-state comparison ==")
    cols = [
        "estimate",
        "value",
        "ci_low",
        "ci_high",
        "target_estimand",
        "own_estimand_truth",
        "covers_own_estimand",
        "covers_steady_state",
        "error_vs_steady_state_pp",
    ]
    print(pd.DataFrame(tc["comparison"])[cols].to_string(index=False))
    print(f"\n== Lambda == {tc['lambda']}")
    ss = res["overall"]["lambda_sensitivity_summary"]
    print(f"Pooled sensitivity over lambda {ss['lambda_range']}: {ss}")
    print(
        f"Naive overstates true steady state by {tc['naive_overstatement_vs_truth_pp']:.2f} pp "
        f"({tc['naive_overstatement_vs_truth_rel']:.0%})"
    )
    d = res["decision"]
    print("\n== Decision inputs ==")
    for k in ("p_tau_inf_gt_0", "p_tau_inf_gt_break_even", "p_tau_inf_gt_min_practical"):
        print(f"  {k}: {d[k]:.3f}")
    print(f"  profit per 1M viewers: {d['steady_state_profit_per_1m_viewers_4wk_usd']}")
    print("\n== Segments ==")
    for k, s in res["segments"].items():
        fx, bt = s["fixed_lambda_fit"], s["bootstrap"]["tau_inf"]
        print(
            f"  {k}: free tau_inf {s['fit']['tau_inf']:+.4f} "
            f"[{bt['ci_low']:+.4f}, {bt['ci_high']:+.4f}]"
            f" | fixed-lambda {fx['tau_inf']:+.4f} [{fx['tau_inf_ci']['ci_low']:+.4f}, "
            f"{fx['tau_inf_ci']['ci_high']:+.4f}] P>BE {fx['p_tau_inf_gt']['break_even']:.3f}"
            f" | truth {tc['segments'][k]['truth_steady_state']:+.4f}"
        )
    print(f"Wrote {NOVELTY_RESULTS}")


def _qini_title(res: dict, tc: dict) -> str:
    """Data-driven Qini figure title: best model, share of oracle, and whether it is separable."""
    best = res["best_model"]
    bl = res["models"][best]["label"]
    diffs = res["qini_bootstrap"]["diff_vs_best"]
    beats_random = diffs.get("random", {"ci_low": 1})["ci_low"] > 0
    others = [d for k, d in diffs.items() if k != "random"]
    separable = all(d["ci_low"] > 0 for d in others)
    head = f"{bl} has the top Qini ({tc['models'][best]['qini_share_of_oracle']:.0%} of oracle)"
    vs_random = "beats random" if beats_random else "is not separable from random"
    vs_models = "and the other learners" if separable else "but not from the other learners"
    if not beats_random:
        vs_models = "or the other learners" if not separable else "but beats the other learners"
    return f"{head};\non test-set noise it {vs_random} {vs_models}"


def run_m5a() -> dict:
    """Uplift models on the simulated experiment, truth validation, figures, JSON."""
    acfg, scfg = load_config("analysis_config"), load_config("sim_config")
    ucfg = acfg["uplift"]
    viewers, _ = load_viewer_data()
    t0 = time.perf_counter()
    res = run_uplift_sim(viewers, acfg, scfg["viewers"]["n_weeks"])
    print(f"M5a models + evaluation: {time.perf_counter() - t0:.0f}s")

    tau_true = load_true_cate(res["_test"]["viewer_id"].to_numpy())
    tc = uplift_truth_check(res, tau_true, ucfg["n_curve_points"])
    res["truth"] = {k: v for k, v in tc.items()}
    best, models = res["best_model"], res["models"]
    bl = models[best]["label"]

    save_figure(
        qini_plot(
            models,
            tc["oracle_curve"],
            _qini_title(res, tc),
            random=res["random"],
        ),
        "m5_qini_simulated",
    )
    save_figure(calibration_plot(models, tc["models"]), "m5_calibration")
    seg_key = " x ".join(ucfg["segment_tables"][0])
    save_figure(
        segment_cate_plot(
            res["segments"][seg_key],
            best,
            bl,
            tc["segments"][seg_key],
            f"Segment CATE ({seg_key}): {bl} vs observed vs truth",
        ),
        "m5_segment_cate",
    )
    imp = res["importance"]["shap_surrogate"]
    save_figure(
        importance_plot(
            imp,
            f"{bl} CATE is driven by {imp[0]['feature']} ({imp[0]['share']:.0%}) and "
            f"{imp[1]['feature']} ({imp[1]['share']:.0%})",
        ),
        "m5_importance",
    )
    pol = res["policy"]
    cur = pol["profit_curves"][best]
    est_rows = {r["policy"]: r for r in pol["rows"]}
    true_rows = {r["policy"]: r for r in tc["policy_rows"]}
    markers = [
        {
            "label": f"{k} (true)",
            "share": r["share_targeted"],
            "value": true_rows[k]["true_profit_per_viewer"],
        }
        for k, r in est_rows.items()
        if k != "treat none"
    ]
    oracle = tc["policy_rows"][-1]
    markers.append(
        {
            "label": "oracle threshold policy (true)",
            "share": oracle["share_targeted"],
            "value": oracle["true_profit_per_viewer"],
            "marker": "*",
        }
    )
    rule = next(k for k in est_rows if k.startswith("rule"))
    gap = true_rows["treat all"]["true_profit_per_viewer"]
    save_figure(
        profit_curve_plot(
            cur["fraction"],
            cur["estimated_profit"],
            cur["estimated_se"],
            {"model": tc["profit_curves_true"][best], "oracle": tc["profit_curves_true"]["oracle"]},
            markers,
            bl,
            f"True profit per 1M viewers: treat-all ${gap * 1e6:,.0f}, simple rule "
            f"${true_rows[rule]['true_profit_per_viewer'] * 1e6:,.0f}, oracle "
            f"${oracle['true_profit_per_viewer'] * 1e6:,.0f}",
        ),
        "m5_policy_profit",
    )
    rule_share = true_rows[rule]["true_profit_per_viewer"] / oracle["true_profit_per_viewer"]
    ml = next(r for r in tc["policy_rows"] if r["kind"] == "model_top_validation")
    ml_share = ml["true_profit_per_viewer"] / oracle["true_profit_per_viewer"]
    save_figure(
        policy_comparison_plot(
            pol["rows"],
            tc["policy_rows"],
            f"Simple rule earns {rule_share:.0%} of oracle profit; "
            f"validation-tuned ML targeting {ml_share:.0%}",
        ),
        "m5_policy_comparison",
    )
    out = strip_private(res)
    _update_uplift_json("simulated", out)
    return out


def _print_m5a_summary(res: dict) -> None:
    pd.set_option("display.width", 220)
    tc = res["truth"]
    rows = []
    for k, m in res["models"].items():
        rows.append(
            {
                "model": m["label"],
                "qini": m["qini_coefficient"],
                "val_qini": m["validation_qini_coefficient"],
                "qini_ci": f"[{m['qini_ci']['ci_low']:.2e}, {m['qini_ci']['ci_high']:.2e}]",
                "qini/oracle": tc["models"][k]["qini_share_of_oracle"],
                "auuc": m["auuc"],
                "spearman": tc["models"][k]["spearman"],
                "pearson": tc["models"][k]["pearson"],
                "rmse": tc["models"][k]["rmse"],
                "rmse_const": tc["models"][k]["rmse_constant_ate"],
                "sd_hat": m["tau_hat_sd"],
                "secs": m["fit_seconds"],
            }
        )
    print("\n== Models ==")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"random {res['random']}")
    print(f"oracle qini {tc['oracle_qini_coefficient']:.3e}; diff vs best {res['qini_bootstrap']}")
    print("\n== Policies (per 1M viewers) ==")
    est = pd.DataFrame(res["policy"]["rows"])
    tru = pd.DataFrame(tc["policy_rows"])
    m = tru.merge(est, on="policy", how="left", suffixes=("_true", ""))
    for c in ("true_profit_per_viewer", "profit_per_viewer", "se"):
        m[c] = m[c] * 1e6
    print(m.to_string(index=False))
    print(f"Wrote {UPLIFT_RESULTS}")


def run_m5b() -> dict:
    """Criteo: ATE, exposure, best-2 learners from M5a; figures; JSON section."""
    acfg = load_config("analysis_config")
    sim = json.loads(UPLIFT_RESULTS.read_text())["simulated"]
    ranked = sorted(sim["models"], key=lambda k: -sim["models"][k]["validation_qini_coefficient"])
    learners = ranked[:2]
    t0 = time.perf_counter()
    df = load_criteo()
    print(f"Criteo loaded: {len(df):,} rows ({time.perf_counter() - t0:.0f}s)")
    res = run_uplift_criteo(df, acfg, learners)
    res["source"] = criteo_source()
    res["citation"] = (
        "Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R. (2018). A Large Scale Benchmark "
        "for Uplift Modeling. AdKDD @ KDD 2018. Criteo Uplift Prediction Dataset v2.1, "
        "CC BY-NC-SA 4.0."
    )
    print(f"M5b total: {time.perf_counter() - t0:.0f}s")
    up = res["uplift"]
    ex = res["exposure"]
    v = ex["outcomes"]["visit"]
    save_figure(
        exposure_effects_plot(
            ex,
            f"Only {ex['p_exposed_given_treated']:.1%} of assigned users were exposed: the "
            f"effect on the exposed is {v['exposed_effect_iv_abs'] / v['itt_abs']:.0f}x the ITT",
        ),
        "m5_criteo_exposure",
    )
    best = up["best_by_median"]
    save_figure(
        qini_plot(
            up["models"],
            None,
            f"Criteo ({up['outcome']}): {up['models'][best]['label']} Qini "
            + (
                "is above random (paired bootstrap)"
                if up["diff_vs_best"].get("random", {"ci_low": -1})["ci_low"] > 0
                else "is not separable from random"
            ),
            random=up["random"],
            outcome_label=f"{up['outcome']}s",
            unit_label="Users",
        ),
        "m5_criteo_qini",
    )
    _update_uplift_json("criteo", res)
    return res


def _print_m5b_summary(res: dict) -> None:
    pd.set_option("display.width", 220)
    print("\n== Criteo ATE (ITT) ==")
    print(
        pd.DataFrame(res["ate"])[
            [
                "metric",
                "control_mean",
                "treatment_mean",
                "abs_effect",
                "ci_low",
                "ci_high",
                "rel_effect",
                "rel_ci_low",
                "rel_ci_high",
                "p_value",
                "n_control",
                "n_treatment",
            ]
        ].to_string(index=False)
    )
    ex = res["exposure"]
    print(
        f"share treated {ex['share_treated']:.4f}; "
        f"P(exposed|T) {ex['p_exposed_given_treated']:.4f}; "
        f"P(exposed|C) {ex['p_exposed_given_control']:.4f}"
    )
    for o, r in ex["outcomes"].items():
        print(f"  {o}: {r}")
    up = res["uplift"]
    print(f"\n== Criteo uplift ({up['outcome']}), train {up['n_train']:,}, test {up['n_test']:,}")
    for m in up["models"].values():
        print(
            f"  {m['label']}: qini {m['qini_coefficient']:.3e} CI {m['qini_ci']}, "
            f"auuc {m['auuc']:.3e}, "
            f"qini(conv) {m['qini_coefficient_conversion']:.3e}, u@10% {m['uplift_at_k'][0]}"
        )
    print(f"  random: {up['random']}")
    print(f"  diff vs best ({up['best_by_median']}): {up['diff_vs_best']}")
    print(f"Wrote {UPLIFT_RESULTS}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=["m3", "m4", "m5a", "m5b", "all"], default="all")
    parser.add_argument("--skip-coverage", action="store_true")
    args = parser.parse_args()
    if args.step in ("m3", "all"):
        _print_summary(run_m3(args.skip_coverage))
    if args.step in ("m4", "all"):
        _print_m4_summary(run_m4())
    if args.step in ("m5a", "all"):
        _print_m5a_summary(run_m5a())
    if args.step in ("m5b", "all"):
        _print_m5b_summary(run_m5b())


if __name__ == "__main__":
    main()
