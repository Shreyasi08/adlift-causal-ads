"""Phase 1 analysis pipeline. M3: viewer A/B test -> outputs/viewer_ab_results.json + figures.

Usage: python pipelines/run_phase1.py [--skip-coverage]
  --skip-coverage  reuse the coverage study from the existing results JSON (saves ~2 min)
"""

from __future__ import annotations

import argparse
import copy
import json
import time

import pandas as pd

from adlift.analysis.viewer_ab import key_results_table, run_viewer_ab, srm_checks
from adlift.config import load_config
from adlift.data.io import OUTPUTS_DIR, load_viewer_data, write_json
from adlift.simulate.viewers import simulate_viewer_experiment
from adlift.validation.recovery import coverage_study, load_true_effects, truth_check
from adlift.viz.plots import coverage_plot, segment_forest_plot, variance_reduction_plot
from adlift.viz.style import save_figure

RESULTS = OUTPUTS_DIR / "viewer_ab_results.json"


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-coverage", action="store_true")
    args = parser.parse_args()
    _print_summary(run_m3(args.skip_coverage))


if __name__ == "__main__":
    main()
