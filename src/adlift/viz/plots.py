"""Report figures (static matplotlib, consistent style from viz.style)."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from adlift.viz.style import REFERENCE, SERIES, TEXT_SECONDARY, apply_style

_SEG_LABELS = {
    ("device", "mobile"): "Mobile",
    ("device", "desktop"): "Desktop",
    ("device", "ctv"): "CTV",
    ("is_new_viewer", "True"): "New viewers",
    ("is_new_viewer", "False"): "Returning viewers",
}


def segment_forest_plot(
    overall: dict[str, Any],
    segments: list[dict[str, Any]],
    min_practical: float,
    break_even: float,
) -> Figure:
    """Forest plot of relative lift (95% CI) overall and by pre-registered segment."""
    apply_style()
    rows = [("All viewers", overall)] + [
        (_SEG_LABELS.get((s["segment"], s["value"]), f"{s['segment']}={s['value']}"), s)
        for s in segments
    ]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(rows) + 1.6))
    y = np.arange(len(rows))[::-1]
    for yi, (label, r) in zip(y, rows, strict=True):
        is_overall = label == "All viewers"
        color = SERIES[0]
        ax.plot(
            [r["rel_ci_low"] * 100, r["rel_ci_high"] * 100],
            [yi, yi],
            color=color,
            lw=2,
            solid_capstyle="round",
        )
        ax.plot(
            r["rel_effect"] * 100,
            yi,
            "D" if is_overall else "o",
            color=color,
            ms=9 if is_overall else 7,
            mec="white",
            mew=1.5,
        )
        p = r.get("holm_p_value", r["p_value"])
        ax.annotate(
            f"{r['rel_effect']:+.1%}  (p{'≈' if p >= 0.001 else '<'}"
            f"{max(p, 0.001):.3f}{' Holm' if 'holm_p_value' in r else ''})",
            (r["rel_ci_high"] * 100, yi),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT_SECONDARY,
        )
    for x, lab, ls in (
        (0, "no effect", "-"),
        (break_even * 100, f"break-even ({break_even:+.2%})", "--"),
        (min_practical * 100, f"min. practical lift ({min_practical:+.0%})", ":"),
    ):
        ax.axvline(x, color=REFERENCE, lw=1, ls=ls, label=lab)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_ylim(-0.7, y.max() + 0.7)
    lo = min(r["rel_ci_low"] for _, r in rows) * 100
    hi = max(r["rel_ci_high"] for _, r in rows) * 100
    ax.set_xlim(min(lo, -1) - 1, hi + 4.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Relative lift in 4-week conversion rate (%, 95% CI)")
    best = max(segments, key=lambda s: s["rel_effect"])
    best_label = _SEG_LABELS.get((best["segment"], best["value"]), best["value"])
    null = [lab for lab, r in rows[1:] if r["rel_ci_low"] <= 0 <= r["rel_ci_high"]]
    tail = f"; {' and '.join(null)} CIs include zero" if null else ""
    ax.set_title(f"Largest lift: {best_label} ({best['rel_effect']:+.1%}){tail}")
    fig.tight_layout()
    return fig


def variance_reduction_plot(vr: dict[str, list[dict[str, Any]]]) -> Figure:
    """CI half-width relative to the unadjusted estimator, by method, for two metrics."""
    apply_style()
    labels = {"converted": "Conversion rate (primary)", "organic_minutes": "Organic watch minutes"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharex=True)
    for ax, (metric, ests) in zip(axes, vr.items(), strict=True):
        names = [e["method"].replace("_", " ").replace("cuped", "CUPED") for e in ests]
        ratios = [e["ci_width_ratio"] * 100 for e in ests]
        y = np.arange(len(ests))[::-1]
        ax.barh(y, ratios, color=SERIES[0], height=0.55)
        for yi, r, e in zip(y, ratios, ests, strict=True):
            ax.annotate(
                f"{r:.1f}%  (VR {e['variance_reduction']:.2%})",
                (r, yi),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=TEXT_SECONDARY,
            )
        ax.set_yticks(y, names)
        ax.set_xlim(0, 135)
        ax.grid(axis="y", visible=False)
        ax.set_title(labels.get(metric, metric))
        ax.set_xlabel("95% CI width vs unadjusted (%)")
    org = vr["organic_minutes"]
    fig.suptitle(
        f"Pre-period covariates cut organic-minutes CI width by {1 - org[-1]['ci_width_ratio']:.0%}"
        f" but primary-metric CI by only {1 - vr['converted'][-1]['ci_width_ratio']:.1%}",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    return fig


def coverage_plot(summary: pd.DataFrame, band: tuple[float, float] = (0.93, 0.97)) -> Figure:
    """Empirical 95% CI coverage (Wilson interval) by metric and method."""
    apply_style()
    s = summary.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(s) + 1.6))
    y = np.arange(len(s))[::-1]
    ax.axvspan(*[b * 100 for b in band], color=REFERENCE, alpha=0.12, lw=0)
    ax.axvline(95, color=REFERENCE, lw=1, ls=":")
    for yi, r in zip(y, s.itertuples(), strict=True):
        naive = "naive" in r.method
        c = SERIES[1] if naive else SERIES[0]
        ax.plot([r.coverage_ci_low * 100, r.coverage_ci_high * 100], [yi, yi], color=c, lw=2)
        ax.plot(r.coverage * 100, yi, "o", color=c, ms=7, mec="white", mew=1.5)
        ax.annotate(
            f"{r.coverage:.1%}",
            (r.coverage_ci_high * 100, yi),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT_SECONDARY,
        )
    ax.set_yticks(y, [f"{r.metric.replace('_', ' ')} · {r.method}" for r in s.itertuples()])
    ax.grid(axis="y", visible=False)
    ax.legend(
        handles=[
            Line2D([], [], color=SERIES[0], marker="o", lw=2, label="correct inference"),
            Line2D([], [], color=SERIES[1], marker="o", lw=2, label="naive (iid impressions)"),
        ],
        loc="lower left",
        fontsize=8,
    )
    ax.set_xlim(min(80, s.coverage_ci_low.min() * 100 - 2), 101)
    ax.set_xlabel(
        f"Empirical coverage of nominal 95% CI (%), {int(s.n_sims.iloc[0])} simulations "
        "(bars: Wilson 95% interval; band: 93–97%)"
    )
    naive = s[s.method.str.contains("naive")]
    worst = naive.coverage.min() if len(naive) else np.nan
    ax.set_title(
        f"Correct methods cover ≈95%; naive iid-impression SEs under-cover (down to {worst:.0%})"
    )
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- M4
def _ref_lines(ax, break_even: float, min_practical: float) -> None:
    ax.axhline(0, color=REFERENCE, lw=1)
    ax.axhline(
        break_even * 100, color=REFERENCE, lw=1, ls="--", label=f"break-even ({break_even:+.2%})"
    )
    ax.axhline(
        min_practical * 100,
        color=REFERENCE,
        lw=1,
        ls=":",
        label=f"min. practical lift ({min_practical:+.0%})",
    )


def weekly_decay_plot(
    weekly: list[dict[str, Any]],
    fit: dict[str, Any],
    band: dict[str, np.ndarray],
    truth_weekly: list[float] | None,
    truth_ss: float | None,
    break_even: float,
    min_practical: float,
    title: str,
) -> Figure:
    """Weekly lift (95% CI), fitted decay curve with bootstrap band, true effects overlaid."""
    from adlift.analysis.novelty import decay_curve

    apply_style()
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    grid = band["weeks"]
    n_obs = len(weekly)
    obs = grid <= n_obs
    ax.fill_between(
        grid,
        band["low"] * 100,
        band["high"] * 100,
        color=SERIES[0],
        alpha=0.12,
        lw=0,
        label="fit: 95% bootstrap band",
    )
    curve = decay_curve(grid, fit["tau_inf"], fit["tau_0"], fit["lambda"]) * 100
    ax.plot(grid[obs], curve[obs], color=SERIES[0], lw=2, label="fitted decay curve")
    ax.plot(
        grid[~obs | (grid == n_obs)],
        curve[~obs | (grid == n_obs)],
        color=SERIES[0],
        lw=2,
        ls="--",
        label="extrapolation",
    )
    w = np.array([r["week"] for r in weekly])
    est = np.array([r["rel_effect"] for r in weekly]) * 100
    lo = np.array([r["rel_ci_low"] for r in weekly]) * 100
    hi = np.array([r["rel_ci_high"] for r in weekly]) * 100
    ax.errorbar(
        w,
        est,
        yerr=[est - lo, hi - est],
        fmt="o",
        color=SERIES[0],
        ms=7,
        mec="white",
        mew=1.5,
        elinewidth=2,
        capsize=0,
        label="weekly estimate (95% CI)",
        zorder=3,
    )
    if truth_weekly is not None:
        ax.plot(
            w,
            np.array(truth_weekly) * 100,
            "D",
            color=SERIES[1],
            ms=6,
            mec="white",
            mew=1,
            label="true weekly effect (simulation)",
            zorder=4,
        )
    if truth_ss is not None:
        ax.axhline(
            truth_ss * 100,
            color=SERIES[1],
            lw=1.5,
            ls="-.",
            label=f"true steady state ({truth_ss:+.2%})",
        )
    _ref_lines(ax, break_even, min_practical)
    ax.set_xlim(0.6, grid.max() + 0.2)
    ax.set_xticks(np.arange(1, int(grid.max()) + 1))
    ax.set_xlabel("Week of test (weeks 5+ are extrapolated)")
    ax.set_ylabel("Relative lift in weekly conversion (%)")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8)
    fig.tight_layout()
    return fig


def tau_inf_histogram(
    boot_tau_inf: np.ndarray,
    break_even: float,
    min_practical: float,
    truth: float | None,
    probs: dict[str, float],
) -> Figure:
    """Bootstrap distribution of the steady-state lift with decision thresholds."""
    apply_style()
    x = np.asarray(boot_tau_inf) * 100
    lo, hi = np.percentile(x, [1, 99])
    shown = x[(x >= lo) & (x <= hi)]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.hist(shown, bins=80, color=SERIES[0], edgecolor="white", linewidth=0.3)
    ax.axvline(0, color=REFERENCE, lw=1)
    ax.axvline(
        break_even * 100,
        color=REFERENCE,
        lw=1.2,
        ls="--",
        label=f"break-even {break_even:+.2%}: P(above) = {probs['break_even']:.1%}",
    )
    ax.axvline(
        min_practical * 100,
        color=REFERENCE,
        lw=1.2,
        ls=":",
        label=f"min. practical {min_practical:+.0%}: P(above) = {probs['min_practical']:.1%}",
    )
    if truth is not None:
        ax.axvline(truth * 100, color=SERIES[1], lw=1.5, ls="-.", label=f"truth {truth:+.2%}")
    ax.set_xlabel(f"Bootstrap steady-state lift τ∞ (%), central 98% of {len(x):,} replicates shown")
    ax.set_ylabel("Replicates")
    ax.set_title(
        f"τ∞ is weakly identified: wide, skewed bootstrap distribution "
        f"(P > break-even = {probs['break_even']:.0%})"
    )
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def segment_decay_plot(
    segments: dict[str, dict[str, Any]],
    truths: dict[str, dict[str, Any]] | None,
    break_even: float,
    min_practical: float,
) -> Figure:
    """Per-segment weekly lifts with free and shared-lambda decay fits."""
    from adlift.analysis.novelty import decay_curve

    apply_style()
    names = list(segments)
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    grid = np.linspace(1, 8, 141)
    for ax, name in zip(axes, names, strict=True):
        s = segments[name]
        w = np.array([r["week"] for r in s["weekly"]])
        est = np.array([r["rel_effect"] for r in s["weekly"]]) * 100
        lo = np.array([r["rel_ci_low"] for r in s["weekly"]]) * 100
        hi = np.array([r["rel_ci_high"] for r in s["weekly"]]) * 100
        ax.errorbar(
            w,
            est,
            yerr=[est - lo, hi - est],
            fmt="o",
            color=SERIES[0],
            ms=7,
            mec="white",
            mew=1.5,
            elinewidth=2,
            capsize=0,
            label="weekly estimate (95% CI)",
            zorder=3,
        )
        f = s["fit"]
        ax.plot(
            grid,
            decay_curve(grid, f["tau_inf"], f["tau_0"], f["lambda"]) * 100,
            color=SERIES[0],
            lw=1.5,
            alpha=0.6,
            label="free 3-parameter fit",
        )
        fx = s["fixed_lambda_fit"]
        ax.plot(
            grid,
            decay_curve(grid, fx["tau_inf"], fx["tau_0"], fx["lambda"]) * 100,
            color=SERIES[2],
            lw=2,
            ls="--",
            label=f"shared-λ fit (λ = {fx['lambda']:.2f})",
        )
        if truths and name in truths:
            tw = truths[name]
            ax.plot(
                w,
                np.array(tw["weekly"]) * 100,
                "D",
                color=SERIES[1],
                ms=6,
                mec="white",
                label="true weekly effect",
                zorder=4,
            )
            ax.axhline(
                tw["steady_state"] * 100,
                color=SERIES[1],
                lw=1.5,
                ls="-.",
                label="true steady state",
            )
        _ref_lines(ax, break_even, min_practical)
        ci = fx["tau_inf_ci"]
        ax.set_title(
            f"{name.upper() if name == 'ctv' else name.capitalize()}: shared-λ τ∞ = "
            f"{fx['tau_inf']:+.1%} [{ci['ci_low']:+.1%}, {ci['ci_high']:+.1%}]"
        )
        ax.set_xlabel("Week")
        lim = max(15, np.nanmax(np.abs(np.r_[lo, hi])) + 2)
        ax.set_ylim(-lim, lim)
    axes[0].set_ylabel("Relative lift in weekly conversion (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    parts = [
        f"{n.upper() if n == 'ctv' else n} {segments[n]['fixed_lambda_fit']['tau_inf']:+.1%} "
        f"(P > break-even {segments[n]['fixed_lambda_fit']['p_tau_inf_gt']['break_even']:.0%})"
        for n in names
    ]
    fig.suptitle(
        "Shared-λ steady-state lift: " + "; ".join(parts),
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def exposure_plot(exposure: dict[str, Any]) -> Figure:
    """Lift by exposure bucket: post-treatment cumulative exposure (descriptive) and
    pre-treatment ad frequency (valid subgroups)."""
    apply_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    post = pd.DataFrame(exposure["post_treatment_cumulative_exposure"])
    for i, (wk, g) in enumerate(post.groupby("week")):
        x = g["bucket"].to_numpy() + (i - 1) * 0.08
        a.errorbar(
            x,
            g["rel_effect"] * 100,
            yerr=[
                (g["rel_effect"] - g["rel_ci_low"]) * 100,
                (g["rel_ci_high"] - g["rel_effect"]) * 100,
            ],
            fmt="o-",
            color=SERIES[i],
            ms=6,
            mec="white",
            lw=1.5,
            elinewidth=1.5,
            label=f"week {wk}",
        )
    a.axhline(0, color=REFERENCE, lw=1)
    a.set_xticks(
        sorted(post["bucket"].unique()), [f"Q{k}" for k in sorted(post["bucket"].unique())]
    )
    a.set_xlabel("Quartile of cumulative impressions before the week (post-treatment)")
    a.set_ylabel("Relative lift in weekly conversion (%)")
    a.set_title("Descriptive only: exposure is post-treatment")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8)

    pre = pd.DataFrame(exposure["pre_treatment_ad_frequency"])
    for i, (wk, g) in enumerate(pre.groupby("week")):
        x = g["bucket"].to_numpy() + (i - 0.5) * 0.1
        b.errorbar(
            x,
            g["rel_effect"] * 100,
            yerr=[
                (g["rel_effect"] - g["rel_ci_low"]) * 100,
                (g["rel_ci_high"] - g["rel_effect"]) * 100,
            ],
            fmt="o-",
            color=SERIES[i],
            ms=6,
            mec="white",
            lw=1.5,
            elinewidth=1.5,
            label=f"week {wk}",
        )
    b.axhline(0, color=REFERENCE, lw=1)
    b.set_xticks(sorted(pre["bucket"].unique()), [f"Q{k}" for k in sorted(pre["bucket"].unique())])
    b.set_xlabel("Quartile of expected weekly ad impressions (pre-treatment)")
    b.set_title("Valid subgroups, but too noisy to resolve fatigue")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
    both = pd.concat([post, pre])
    half = 50 * (both["rel_ci_high"] - both["rel_ci_low"])
    fig.suptitle(
        f"Fatigue by exposure: per-bucket weekly 95% CIs are ±{half.min():.0f}–"
        f"{half.max():.0f} pp, too wide to resolve fatigue",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    return fig


def lambda_sensitivity_plot(
    panels: dict[str, list[dict[str, Any]]],
    true_lambda: dict[str, float] | None,
    true_tau_inf: dict[str, float] | None,
    fitted_lambda: float,
    break_even: float,
    min_practical: float,
) -> Figure:
    """tau_inf (95% bootstrap CI) as a function of a fixed decay rate, one panel per population."""
    apply_style()
    names = list(panels)
    fig, axes = plt.subplots(1, len(names), figsize=(5.0 * len(names), 4.2))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names, strict=True):
        df = pd.DataFrame(panels[name])
        ax.fill_between(
            df["lambda"],
            df["tau_inf_ci_low"] * 100,
            df["tau_inf_ci_high"] * 100,
            color=SERIES[0],
            alpha=0.15,
            lw=0,
            label="95% bootstrap CI",
        )
        ax.plot(df["lambda"], df["tau_inf"] * 100, color=SERIES[0], lw=2, label="τ∞ given λ")
        ax.axvline(
            fitted_lambda, color=SERIES[0], lw=1, ls=":", label=f"fitted λ ({fitted_lambda:.2f})"
        )
        if true_lambda and name in true_lambda:
            ax.axvline(
                true_lambda[name],
                color=SERIES[1],
                lw=1.5,
                ls="-.",
                label="true λ (simulation)",
            )
        if true_tau_inf and name in true_tau_inf:
            ax.plot(
                [true_lambda[name]] if true_lambda else [],
                [true_tau_inf[name] * 100] if true_lambda else [],
                "D",
                color=SERIES[1],
                ms=7,
                mec="white",
                label="true τ∞ at true λ",
                zorder=4,
            )
        _ref_lines(ax, break_even, min_practical)
        lo, hi = df["tau_inf"].min(), df["tau_inf"].max()
        label = name.upper() if name == "ctv" else name.capitalize()
        ax.set_title(f"{label}: τ∞ spans {lo:+.1%} to {hi:+.1%} over λ grid")
        ax.set_xlabel("Fixed decay rate λ (per week)")
    axes[0].set_ylabel("Steady-state relative lift τ∞ (%)")
    first = pd.DataFrame(panels[names[0]])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(
        f"With λ fixed anywhere in [{first['lambda'].min():.1f}, {first['lambda'].max():.1f}], "
        f"{names[0]} τ∞ stays between {first['tau_inf'].min():+.1%} and "
        f"{first['tau_inf'].max():+.1%} (lowest CI bound {first['tau_inf_ci_low'].min():+.1%})",
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def segment_guardrail_plot(seg: dict[str, Any], title: str) -> Figure:
    """Device x guardrail effects (95% CI) vs non-inferiority thresholds; status by marker."""
    apply_style()
    df = pd.DataFrame(seg["rows"])
    guards = list(dict.fromkeys(df["guardrail"]))
    names = {
        "skip_rate": "Skip rate (pp, absolute)",
        "organic_watch_minutes": "Organic watch minutes (% change)",
        "negative_feedback_per_1k": "Negative feedback per 1k (% change)",
    }
    marker = {"pass": "o", "inconclusive": "s", "breach": "X"}
    color = {"pass": SERIES[0], "inconclusive": SERIES[3], "breach": SERIES[7]}
    fig, axes = plt.subplots(1, len(guards), figsize=(4.4 * len(guards), 3.4), sharey=True)
    for ax, g in zip(np.atleast_1d(axes), guards, strict=True):
        d = df[df["guardrail"] == g].reset_index(drop=True)
        yy = np.arange(len(d))[::-1]
        for yi, r in zip(yy, d.itertuples(), strict=True):
            st = r.status if r.status in marker else ("breach" if "breach" in r.status else "pass")
            ax.errorbar(
                r.estimate * 100,
                yi,
                xerr=[[(r.estimate - r.ci_low) * 100], [(r.ci_high - r.estimate) * 100]],
                fmt=marker[st],
                color=color[st],
                ms=8,
                mec="white",
                elinewidth=2,
            )
        thr = d["threshold"].iloc[0] * 100
        ax.axvline(thr, color=REFERENCE, ls="--", lw=1.2, label="non-inferiority threshold")
        ax.axvline(0, color=REFERENCE, lw=1)
        ax.set_yticks(yy, [s.upper() if s == "ctv" else s.capitalize() for s in d["device"]])
        ax.set_title(names.get(g, g), fontsize=10)
        ax.set_xlabel("Treatment - control")
    handles = [
        Line2D([], [], marker=marker[k], color=color[k], ls="none", ms=8, label=k)
        for k in ("pass", "inconclusive", "breach")
    ] + [Line2D([], [], color=REFERENCE, ls="--", label="threshold (harmful side)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig
