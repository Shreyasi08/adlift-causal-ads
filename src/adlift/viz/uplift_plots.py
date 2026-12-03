"""M5 uplift figures (Qini curves, calibration, segment CATE, importance, profit curves)."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from adlift.viz.style import REFERENCE, SERIES, apply_style

MODEL_COLORS = {"s": SERIES[0], "t": SERIES[1], "x": SERIES[2], "causal_forest": SERIES[3]}


def qini_plot(
    models: dict[str, dict[str, Any]],
    oracle_curve: dict[str, list[float]] | None,
    title: str,
    scale: float = 1e4,
    unit: str = "per 10k treated",
    random: dict[str, Any] | None = None,
    outcome_label: str = "conversions",
    unit_label: str = "Viewers",
) -> Figure:
    """Qini curves per model vs random targeting (and the oracle ranking if known)."""
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    end = None
    for i, (name, m) in enumerate(models.items()):
        c = m["curve"]
        fr, q = np.array(c["fraction"]) * 100, np.array(c["qini"]) * scale
        ci = m.get("qini_ci")
        lab = f"{m['label']} (Qini coef. {m['qini_coefficient'] * scale:.2f}"
        lab += f" [{ci['ci_low'] * scale:.2f}, {ci['ci_high'] * scale:.2f}])" if ci else ")"
        ax.plot(fr, q, color=MODEL_COLORS.get(name, SERIES[i]), lw=2, label=lab)
        end = q[-1]
    if oracle_curve is not None:
        ax.plot(
            np.array(oracle_curve["fraction"]) * 100,
            np.array(oracle_curve["qini"]) * scale,
            color="#1a1a1a",
            lw=1.5,
            ls="--",
            label="oracle: ranked by true τ (simulation only)",
        )
    if end is not None:
        lab = "random targeting"
        if random is not None:
            ci = random["qini_ci"]
            lab += (
                f" (random scores: Qini coef. 95% band [{ci['ci_low'] * scale:.2f}, "
                f"{ci['ci_high'] * scale:.2f}])"
            )
        ax.plot([0, 100], [0, end], color=REFERENCE, lw=1.5, ls=":", label=lab)
    ax.set_xlabel(f"{unit_label} targeted, ranked by predicted uplift (%)")
    ax.set_ylabel(f"Cumulative incremental {outcome_label} ({unit})")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8)
    fig.tight_layout()
    return fig


def calibration_plot(
    models: dict[str, dict[str, Any]], truth: dict[str, dict[str, Any]] | None
) -> Figure:
    """Per decile of predicted CATE: predicted vs observed (test-set A/B) vs true effect."""
    apply_style()
    names = list(models)
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names, strict=True):
        b = pd.DataFrame(models[name]["binned"])
        x = b["bin"].to_numpy()
        ax.errorbar(
            x,
            b["observed"] * 100,
            yerr=1.96 * b["observed_se"] * 100,
            fmt="o",
            color=SERIES[0],
            ms=5,
            mec="white",
            elinewidth=1.5,
            label="observed (test A/B, 95% CI)",
        )
        ax.plot(x, b["mean_predicted"] * 100, color=SERIES[2], lw=2, label="mean predicted τ̂")
        if truth and name in truth:
            ax.plot(
                x,
                np.array(truth[name]["binned_true"]) * 100,
                "D",
                color=SERIES[1],
                ms=5,
                mec="white",
                label="mean true τ (simulation)",
            )
        ax.axhline(0, color=REFERENCE, lw=1)
        title = models[name]["label"]
        if truth and name in truth:
            title += f": Spearman {truth[name]['spearman']:.2f}"
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Decile of predicted τ̂")
        ax.set_xticks(x)
    axes[0].set_ylabel("Effect on 4-week conversion (pp)")
    h, labels = axes[0].get_legend_handles_labels()
    fig.legend(h, labels, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(
        "Calibration by decile of predicted CATE (held-out viewers): predicted vs observed vs true",
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def segment_cate_plot(
    rows: list[dict[str, Any]],
    model_key: str,
    model_label: str,
    truth_rows: list[dict[str, Any]] | None,
    title: str,
) -> Figure:
    """Dot plot of segment CATE: observed (CI), model mean tau_hat, truth."""
    apply_style()
    df = pd.DataFrame(rows)
    if truth_rows:
        df = df.merge(pd.DataFrame(truth_rows)[["segment", "true"]], on="segment")
    df = df.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(df) + 1.6))
    y = np.arange(len(df))
    ax.errorbar(
        df["observed"] * 100,
        y,
        xerr=[
            (df["observed"] - df["observed_ci_low"]) * 100,
            (df["observed_ci_high"] - df["observed"]) * 100,
        ],
        fmt="o",
        color=SERIES[0],
        ms=5,
        mec="white",
        elinewidth=1.5,
        label="observed (test A/B, 95% CI)",
    )
    ax.plot(
        df[f"tau_hat_{model_key}"] * 100,
        y,
        "s",
        color=SERIES[2],
        ms=6,
        mec="white",
        label=f"{model_label} mean τ̂",
    )
    if "true" in df:
        ax.plot(
            df["true"] * 100,
            y,
            "D",
            color=SERIES[1],
            ms=6,
            mec="white",
            label="true mean τ (simulation)",
        )
    ax.axvline(0, color=REFERENCE, lw=1)
    ax.set_yticks(y, df["segment"])
    ax.set_xlabel("Effect on 4-week conversion probability (pp)")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8)
    fig.tight_layout()
    return fig


def importance_plot(rows: list[dict[str, Any]], title: str) -> Figure:
    """Horizontal bars of mean |SHAP| share per original feature."""
    apply_style()
    df = pd.DataFrame(rows).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(df) + 1.4))
    ax.barh(df["feature"], df["share"] * 100, color=SERIES[0], height=0.6)
    for yv, v in enumerate(df["share"] * 100):
        ax.text(v + 0.5, yv, f"{v:.0f}%", va="center", fontsize=8)
    ax.set_xlabel("Share of mean |SHAP| of the CATE surrogate (%)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def profit_curve_plot(
    fractions: list[float],
    estimated: list[float],
    estimated_se: list[float],
    true_curves: dict[str, list[float]] | None,
    markers: list[dict[str, Any]],
    model_label: str,
    title: str,
    scale: float = 1e6,
) -> Figure:
    """Incremental profit per 1M viewers vs share targeted (model-ranked), with policy markers."""
    apply_style()
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    fr = np.array(fractions) * 100
    est, se = np.array(estimated) * scale, np.array(estimated_se) * scale
    ax.fill_between(fr, est - 1.96 * se, est + 1.96 * se, color=SERIES[0], alpha=0.15, lw=0)
    ax.plot(fr, est, color=SERIES[0], lw=2, label=f"{model_label} ranking: estimated (95% CI)")
    if true_curves:
        if "model" in true_curves:
            ax.plot(
                fr,
                np.array(true_curves["model"]) * scale,
                color=SERIES[0],
                lw=1.5,
                ls="--",
                label=f"{model_label} ranking: true profit",
            )
        if "oracle" in true_curves:
            ax.plot(
                fr,
                np.array(true_curves["oracle"]) * scale,
                color="#1a1a1a",
                lw=1.5,
                ls="--",
                label="oracle ranking: true profit",
            )
    for i, m in enumerate(markers):
        ax.plot(
            m["share"] * 100,
            m["value"] * scale,
            m.get("marker", "o"),
            color=SERIES[(i + 1) % len(SERIES)],
            ms=16 if m.get("marker") == "*" else 9,
            mec="white",
            mew=1.5,
            label=m["label"],
            zorder=5,
        )
    ax.axhline(0, color=REFERENCE, lw=1)
    ax.set_xlabel("Viewers given AI creatives (%)")
    ax.set_ylabel("Incremental profit per 1M viewers, 4 weeks (USD)")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8)
    fig.tight_layout()
    return fig


def exposure_effects_plot(exposure: dict[str, Any], title: str) -> Figure:
    """ITT vs IV effect on the exposed vs naive comparisons, per outcome (absolute pp)."""
    apply_style()
    outs = list(exposure["outcomes"])
    fig, axes = plt.subplots(1, len(outs), figsize=(5.4 * len(outs), 3.4))
    axes = np.atleast_1d(axes)
    kinds = [
        ("itt_abs", "itt_ci", "ITT: assigned vs control (causal)"),
        (
            "exposed_effect_iv_abs",
            "exposed_effect_iv_ci",
            "effect on exposed: ITT / P(exposed) (causal)",
        ),
        (
            "naive_exposed_vs_control_abs",
            "naive_exposed_vs_control_ci",
            "naive: exposed vs control (biased)",
        ),
        (
            "treated_unexposed_vs_control_abs",
            "treated_unexposed_vs_control_ci",
            "assigned but unexposed vs control (selection)",
        ),
    ]
    for ax, o in zip(axes, outs, strict=True):
        r = exposure["outcomes"][o]
        y = np.arange(len(kinds))[::-1]
        for yi, (k, ci, _lab), c in zip(
            y, kinds, [SERIES[0], SERIES[2], SERIES[1], SERIES[3]], strict=True
        ):
            v, (lo, hi) = r[k] * 100, (np.array(r[ci]) * 100)
            ax.errorbar(
                v, yi, xerr=[[v - lo], [hi - v]], fmt="o", color=c, ms=7, mec="white", elinewidth=2
            )
        ax.axvline(0, color=REFERENCE, lw=1)
        ax.set_yticks(y, [k[2] for k in kinds] if ax is axes[0] else [""] * len(kinds))
        ax.set_xlabel(f"Effect on {o} rate (pp)")
        ax.set_title(f"{o} (control rate {r['control_rate']:.2%})", fontsize=10)
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def policy_comparison_plot(
    est_rows: list[dict[str, Any]], true_rows: list[dict[str, Any]], title: str, scale: float = 1e6
) -> Figure:
    """True profit per policy (bars) with the held-out estimate and 95% CI (dots)."""
    apply_style()
    est = {r["policy"]: r for r in est_rows}
    rows = [r for r in true_rows if r.get("kind") != "baseline" or r["policy"] == "treat all"]
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(rows) + 1.6))
    y = np.arange(len(rows))[::-1]
    colors = {
        "baseline": REFERENCE,
        "rule": SERIES[2],
        "model_threshold": SERIES[0],
        "model_top_validation": SERIES[0],
        "model_top_test_cautionary": "#c9c9c9",
        "oracle": "#1a1a1a",
    }
    short = {
        "baseline": "Treat all",
        "rule": "Rule: all except CTV",
        "model_threshold": "ML: treat if τ̂ × value > cost",
        "model_top_validation": "ML: top-f, f chosen on validation",
        "model_top_test_cautionary": "ML: top-f, f chosen on test (winner's curse)",
        "oracle": "Oracle (true τ, simulation only)",
    }
    for yi, r in zip(y, rows, strict=True):
        k = r.get("kind") or "baseline"
        ax.barh(
            yi,
            r["true_profit_per_viewer"] * scale,
            color=colors[k],
            height=0.55,
            hatch="//" if k == "model_top_test_cautionary" else None,
            edgecolor="white",
        )
        ax.text(
            r["true_profit_per_viewer"] * scale + 150,
            yi + 0.18,
            f"${r['true_profit_per_viewer'] * scale:,.0f}",
            va="center",
            fontsize=8,
        )
        if r["policy"] in est:
            e = est[r["policy"]]
            v, se = e["profit_per_viewer"] * scale, e["se"] * scale
            ax.errorbar(
                v,
                yi - 0.12,
                xerr=1.96 * se,
                fmt="o",
                color=SERIES[1],
                ms=5,
                mec="white",
                elinewidth=1.2,
                label="_est",
            )
    ax.set_yticks(y, [short.get(r.get("kind") or "baseline", r["policy"]) for r in rows])
    ax.axvline(0, color=REFERENCE, lw=1)
    ax.set_xlabel("Incremental profit per 1M viewers, 4 weeks (USD)")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(color=REFERENCE, label="true profit (bar; color = policy type)"),
            Line2D(
                [],
                [],
                marker="o",
                color=SERIES[1],
                ls="none",
                label="estimate on held-out A/B data (95% CI)",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
        fontsize=8,
    )
    ax.set_title(title)
    fig.tight_layout()
    return fig
