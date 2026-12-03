"""Phase 1 analysis pipeline.

M3: viewer A/B test       -> outputs/viewer_ab_results.json + reports/figures/m3_*.png
M4: novelty & fatigue     -> outputs/novelty_results.json   + reports/figures/m4_*.png

Usage: python pipelines/run_phase1.py [--step m3|m4|all] [--skip-coverage]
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
from adlift.analysis.viewer_ab import key_results_table, run_viewer_ab, srm_checks
from adlift.config import load_config
from adlift.data.io import OUTPUTS_DIR, load_viewer_data, write_json
from adlift.simulate.viewers import simulate_viewer_experiment
from adlift.validation.recovery import (
    coverage_study,
    load_true_decay,
    load_true_effects,
    novelty_truth_check,
    truth_check,
)
from adlift.viz.plots import (
    coverage_plot,
    exposure_plot,
    lambda_sensitivity_plot,
    segment_decay_plot,
    segment_forest_plot,
    tau_inf_histogram,
    variance_reduction_plot,
    weekly_decay_plot,
)
from adlift.viz.style import save_figure

RESULTS = OUTPUTS_DIR / "viewer_ab_results.json"
NOVELTY_RESULTS = OUTPUTS_DIR / "novelty_results.json"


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=["m3", "m4", "all"], default="all")
    parser.add_argument("--skip-coverage", action="store_true")
    args = parser.parse_args()
    if args.step in ("m3", "all"):
        _print_summary(run_m3(args.skip_coverage))
    if args.step in ("m4", "all"):
        _print_m4_summary(run_m4())


if __name__ == "__main__":
    main()
