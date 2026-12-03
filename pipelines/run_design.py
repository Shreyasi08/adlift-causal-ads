"""M2: power analysis from simulated control-arm data -> outputs/, figure, experiment_design.md."""

from __future__ import annotations

from adlift.config import PROJECT_ROOT, load_config
from adlift.data.io import OUTPUTS_DIR, load_viewer_data, write_json
from adlift.design import (
    break_even_analysis,
    estimate_design_inputs,
    holdout_power,
    launch_holdout_design,
    mde_by_duration,
    mde_curve,
    plot_power_analysis,
    power_analysis,
    segment_gate_design,
)
from adlift.reporting import render_file
from adlift.viz.style import save_figure

TEMPLATE = PROJECT_ROOT / "reports" / "templates" / "experiment_design.md"
REPORT = PROJECT_ROOT / "reports" / "experiment_design.md"


def _pct(x: float, nd: int = 2) -> str:
    return f"{x * 100:.{nd}f}%"


def main() -> None:
    acfg, scfg = load_config("analysis_config"), load_config("sim_config")
    viewers, panel = load_viewer_data()
    inputs = estimate_design_inputs(viewers, panel, acfg["design"]["cuped_covariates"])
    res = power_analysis(inputs, acfg)
    be = break_even_analysis(inputs, acfg)
    ho = holdout_power(inputs, acfg)
    curve = mde_curve(res["p0"], res["cuped_r2"], acfg)
    dur = mde_by_duration(
        inputs["cumulative_conversion_by_week"], res["cuped_r2"], res["n_total_recommended"], acfg
    )
    weeks_needed = int(dur.loc[dur["mde_cuped"] <= res["min_practical_lift"], "weeks"].min())

    fig = plot_power_analysis(curve, dur, res)
    fig_path = save_figure(fig, "m2_power_analysis")

    configured = scfg["viewers"]["n_viewers"]
    out = {
        "design_inputs": inputs,
        "power_analysis": res,
        "break_even": be,
        "long_term_holdout": ho,
        "launch_holdout": launch_holdout_design(viewers, panel, acfg),
        "segment_gate": segment_gate_design(viewers, panel, acfg),
        "weeks_needed_at_recommended_n": weeks_needed,
        "mde_by_duration": dur.to_dict(orient="records"),
        "configured_n_viewers": configured,
        "configured_meets_requirement": configured >= res["n_total_cuped"],
    }
    write_json(out, OUTPUTS_DIR / "power_analysis.json")

    g = acfg["guardrails"]
    e = acfg["economics"]
    values = {
        "planned_weeks": acfg["planned_weeks"],
        "alpha": acfg["alpha"],
        "power": acfg["power"],
        "srm_alpha": acfg["srm_alpha"],
        "gr_skip": f"{g['skip_rate']['max_abs_increase'] * 100:.0f}",
        "gr_organic": f"{g['organic_watch_minutes']['max_rel_decrease'] * 100:.0f}",
        "gr_negfb": f"{g['negative_feedback_per_1k']['max_rel_increase'] * 100:.0f}",
        "n_control_viewers": f"{inputs['n_control_viewers']:,}",
        "p0": _pct(res["p0"]),
        "mde_rel": _pct(res["min_practical_lift"], 0),
        "mde_abs": f"{res['absolute_mde'] * 100:.3f}",
        "cuped_covariates": ", ".join(f"`{c}`" for c in inputs["cuped_covariates"]),
        "cuped_r2": _pct(res["cuped_r2"]),
        "cuped_r2_by_covariate": ", ".join(
            f"`{k}` {_pct(v)}" for k, v in inputs["cuped_r2_primary_by_covariate"].items()
        ),
        "cuped_r2_organic": _pct(inputs["cuped_r2_organic_minutes"], 0),
        "n_per_arm_unadjusted": f"{res['n_per_arm_unadjusted']:,}",
        "n_total_unadjusted": f"{res['n_total_unadjusted']:,}",
        "n_per_arm_cuped": f"{res['n_per_arm_cuped']:,}",
        "n_total_cuped": f"{res['n_total_cuped']:,}",
        "buffer": _pct(res["buffer"], 0),
        "n_total_recommended": f"{res['n_total_recommended']:,}",
        "cuped_saving": _pct(res["cuped_sample_size_saving"]),
        "mde_at_rec_cuped": _pct(res["mde_at_recommended_cuped"]),
        "power_at_rec": _pct(res["power_at_recommended_cuped"], 1),
        "round_up_to": f"{acfg['design']['round_up_to']:,}",
        "configured_n": f"{configured:,}",
        "config_status": "meets the requirement"
        if out["configured_meets_requirement"]
        else "BELOW the requirement: update sim_config.yaml and re-run `make sim`",
        "mde_by_week": ", ".join(
            f"week {int(r.weeks)} {_pct(r.mde_cuped)}{' (extrap.)' if r.extrapolated else ''}"
            for r in dur.itertuples()
        ),
        "weeks_needed": weeks_needed,
        "segments": ", ".join(acfg["preregistered_segments"]),
        "rev_per_conv": f"{e['revenue_per_conversion']:.2f}",
        "serving_cost": f"{e['ai_serving_cost_per_1k_impressions']:.2f}",
        "creative_cost": f"{e['ai_cost_per_creative']:.2f}",
        "imps_per_creative": f"{e['impressions_per_creative']:,}",
        "cost_per_1k": f"{be['ai_cost_per_1k_impressions']:.3f}",
        "imps_per_viewer": f"{be['impressions_per_viewer_4wk']:.1f}",
        "conv_per_viewer": f"{be['conversions_per_viewer_4wk']:.4f}",
        "cost_per_viewer": f"{be['ai_cost_per_treated_viewer_4wk']:.5f}",
        "rev_per_viewer": f"{be['revenue_per_viewer_4wk']:.4f}",
        "break_even": _pct(be["break_even_relative_lift"]),
        "be_margin": f"{be['margin_over_break_even_pp'] * 100:.2f}",
        "be_ratio": f"{be['min_practical_to_break_even_ratio']:.1f}",
        "be_consistent": "consistent"
        if be["consistent"]
        else "INCONSISTENT: the minimum practical lift is below break-even (flagged for review)",
        "ho_share": _pct(ho["share"], 0),
        "ho_weeks": ho["duration_weeks"],
        "ho_burn_in": ho["burn_in_weeks"],
        "ho_window_start": ho["burn_in_weeks"] + 1,
        "ho_window_end": ho["burn_in_weeks"] + ho["window_weeks"],
        "ho_population": f"{ho['launch_population']:,}",
        "ho_n_holdout": f"{ho['n_holdout']:,}",
        "ho_n_launched": f"{ho['n_launched']:,}",
        "ho_mde": _pct(ho["mde_relative"]),
        "ho_power": _pct(ho["power_at_steady_state_target"], 1),
    }
    render_file(TEMPLATE, REPORT, values)

    print(
        f"Baseline p0 = {res['p0']:.4%}; CUPED R^2 = {res['cuped_r2']:.4%} "
        f"(organic minutes R^2 = {inputs['cuped_r2_organic_minutes']:.1%})"
    )
    print(
        f"n total: unadjusted {res['n_total_unadjusted']:,} | CUPED {res['n_total_cuped']:,} "
        f"| recommended {res['n_total_recommended']:,}"
    )
    print(
        f"MDE at recommended n: {res['mde_at_recommended_cuped']:.3%}; "
        f"power at +{res['min_practical_lift']:.0%}: {res['power_at_recommended_cuped']:.1%}"
    )
    print(
        f"Break-even lift {be['break_even_relative_lift']:.2%} vs min practical "
        f"{be['min_practical_lift']:.0%} -> {values['be_consistent']}"
    )
    print(
        f"Holdout ({ho['share']:.0%} of {ho['launch_population']:,}): MDE {ho['mde_relative']:.2%}"
    )
    print(f"Configured n_viewers = {configured:,} -> {values['config_status']}")
    print(
        f"Wrote {fig_path.relative_to(PROJECT_ROOT)}, outputs/power_analysis.json, "
        f"{REPORT.relative_to(PROJECT_ROOT)}"
    )


if __name__ == "__main__":
    main()
