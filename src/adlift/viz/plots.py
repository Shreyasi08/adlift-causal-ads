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
