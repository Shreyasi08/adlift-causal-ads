"""Uplift-model evaluation: Qini / uplift curves, AUUC, uplift@k, and true-tau metrics.

Conventions. Units are ranked by descending score; ``k`` is the number of top-ranked units.

* Uplift curve: U(k) = (rate_t(k) - rate_c(k)) * k, the estimated incremental outcomes if the
  top k were treated (randomization makes the within-top-k difference in means unbiased).
* Qini curve: Q(k) = Y_t(k) - Y_c(k) * N_t(k) / N_c(k), incremental outcomes among the
  treated units in the top k.

Both are reported per unit of population (divided by n, resp. N_t) on a grid of fractions.
The *coefficient* of a curve is the area between it and the random-targeting line (the
straight line from 0 to the curve's endpoint), so random scores give ~0 and better rankings
give larger values. AUUC is the area under the uplift curve.

The ``tau_*`` functions take a true-effect array; on simulated data the caller (validation
code) supplies it. Nothing here reads ground truth.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def _order(score: np.ndarray, seed: int = 0) -> np.ndarray:
    """Descending order of ``score`` with ties broken at random (seeded)."""
    jitter = np.random.default_rng(seed).random(len(score))
    return np.lexsort((jitter, -np.asarray(score, float)))


def _cumulative(
    y: np.ndarray, t: np.ndarray, score: np.ndarray, n_points: int, seed: int
) -> dict[str, np.ndarray]:
    y, t = np.asarray(y, float), np.asarray(t).astype(bool)
    o = _order(score, seed)
    ys, ts = y[o], t[o]
    n = len(y)
    fr = np.linspace(0, 1, n_points + 1)
    k = np.round(fr * n).astype(int)
    cy_t = np.r_[0.0, np.cumsum(ys * ts)][k]
    cy_c = np.r_[0.0, np.cumsum(ys * ~ts)][k]
    cn_t = np.r_[0, np.cumsum(ts)][k].astype(float)
    cn_c = np.r_[0, np.cumsum(~ts)][k].astype(float)
    return {"fraction": fr, "k": k, "y_t": cy_t, "y_c": cy_c, "n_t": cn_t, "n_c": cn_c, "n": n}


def _area_vs_random(fr: np.ndarray, curve: np.ndarray) -> float:
    random_line = fr * curve[-1]
    return float(np.trapezoid(curve - random_line, fr))


def uplift_curve(
    y: np.ndarray, t: np.ndarray, score: np.ndarray, n_points: int = 100, seed: int = 0
) -> dict[str, Any]:
    """Uplift and Qini curves on a grid of targeted fractions, with coefficients and AUUC."""
    c = _cumulative(y, t, score, n_points, seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate_t = np.where(c["n_t"] > 0, c["y_t"] / c["n_t"], 0.0)
        rate_c = np.where(c["n_c"] > 0, c["y_c"] / c["n_c"], 0.0)
        qini = np.where(c["n_c"] > 0, c["y_t"] - c["y_c"] * c["n_t"] / c["n_c"], 0.0)
    uplift = (rate_t - rate_c) * c["k"] / c["n"]
    qini = qini / max(c["n_t"][-1], 1.0)
    fr = c["fraction"]
    return {
        "fraction": fr,
        "uplift": uplift,
        "qini": qini,
        "auuc": float(np.trapezoid(uplift, fr)),
        "uplift_coefficient": _area_vs_random(fr, uplift),
        "qini_coefficient": _area_vs_random(fr, qini),
    }


def uplift_at_k(
    y: np.ndarray, t: np.ndarray, score: np.ndarray, k: float, alpha: float = 0.05, seed: int = 0
) -> dict[str, float]:
    """Difference in outcome rates (treated - control) among the top fraction ``k``, with CI."""
    y, t = np.asarray(y, float), np.asarray(t).astype(bool)
    top = _order(score, seed)[: int(round(k * len(y)))]
    yt, yc = y[top][t[top]], y[top][~t[top]]
    diff = yt.mean() - yc.mean()
    se = float(np.sqrt(yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc)))
    q = stats.norm.ppf(1 - alpha / 2)
    return {
        "k": float(k),
        "n": int(len(top)),
        "uplift": float(diff),
        "se": se,
        "ci_low": float(diff - q * se),
        "ci_high": float(diff + q * se),
    }


def binned_effects(
    y: np.ndarray,
    t: np.ndarray,
    score: np.ndarray,
    n_bins: int = 10,
    tau_true: np.ndarray | None = None,
) -> list[dict[str, float]]:
    """Calibration by score bin: mean predicted effect vs observed difference in means
    (and mean true effect when supplied). Bin 1 = lowest scores."""
    y, t, score = np.asarray(y, float), np.asarray(t).astype(bool), np.asarray(score, float)
    edges = np.quantile(score, np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(edges, score, side="right") - 1, 0, n_bins - 1)
    rows = []
    for i in range(n_bins):
        m = b == i
        yt, yc = y[m & t], y[m & ~t]
        diff = yt.mean() - yc.mean()
        se = np.sqrt(yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc))
        row = {
            "bin": i + 1,
            "n": int(m.sum()),
            "mean_predicted": float(score[m].mean()),
            "observed": float(diff),
            "observed_se": float(se),
        }
        if tau_true is not None:
            row["mean_true"] = float(np.asarray(tau_true)[m].mean())
        rows.append(row)
    return rows


def tau_metrics(tau_hat: np.ndarray, tau_true: np.ndarray) -> dict[str, float]:
    """Agreement between estimated and true individual effects (simulation only).

    ``rmse_constant_ate`` is the RMSE of predicting the true average effect for everyone,
    the benchmark a CATE model has to beat to add information beyond the ATE.
    """
    tau_hat, tau_true = np.asarray(tau_hat, float), np.asarray(tau_true, float)
    return {
        "spearman": float(stats.spearmanr(tau_hat, tau_true).statistic),
        "pearson": float(np.corrcoef(tau_hat, tau_true)[0, 1]),
        "rmse": float(np.sqrt(np.mean((tau_hat - tau_true) ** 2))),
        "rmse_constant_ate": float(np.std(tau_true)),
        "bias": float(np.mean(tau_hat - tau_true)),
        "sd_tau_hat": float(np.std(tau_hat)),
        "sd_tau_true": float(np.std(tau_true)),
    }


def qini_bootstrap(
    y: np.ndarray,
    t: np.ndarray,
    scores: dict[str, np.ndarray],
    n_boot: int,
    seed: int,
    n_points: int = 100,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired Poisson bootstrap of Qini coefficients for several scores on the same data.

    Each replicate reweights units with Poisson(1) weights shared across all scores, so
    differences between models are compared on identical resamples. Rankings are held fixed
    (the models are not refitted), so this captures test-set sampling noise only.
    """
    y, t = np.asarray(y, float), np.asarray(t).astype(bool)
    n = len(y)
    k = np.round(np.linspace(0, 1, n_points + 1) * n).astype(int)
    fr = k / n
    orders = {name: _order(s) for name, s in scores.items()}
    rng = np.random.default_rng(seed)
    draws = {name: np.empty(n_boot) for name in scores}
    for b in range(n_boot):
        w = rng.poisson(1.0, n).astype(float)
        for name, o in orders.items():
            ws, ys, ts = w[o], y[o], t[o]
            cy_t = np.r_[0.0, np.cumsum(ws * ys * ts)][k]
            cy_c = np.r_[0.0, np.cumsum(ws * ys * ~ts)][k]
            cn_t = np.r_[0.0, np.cumsum(ws * ts)][k]
            cn_c = np.r_[0.0, np.cumsum(ws * ~ts)][k]
            with np.errstate(divide="ignore", invalid="ignore"):
                q = np.where(cn_c > 0, cy_t - cy_c * cn_t / cn_c, 0.0) / cn_t[-1]
            draws[name][b] = _area_vs_random(fr, q)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    out: dict[str, Any] = {"n_boot": n_boot, "models": {}}
    for name, d in draws.items():
        out["models"][name] = {
            "se": float(d.std(ddof=1)),
            "ci_low": float(np.percentile(d, lo)),
            "ci_high": float(np.percentile(d, hi)),
            "p_le_zero": float((d <= 0).mean()),
        }
    best = max(draws, key=lambda m: np.median(draws[m]))
    out["best_by_median"] = best
    out["diff_vs_best"] = {
        name: {
            "ci_low": float(np.percentile(draws[best] - d, lo)),
            "ci_high": float(np.percentile(draws[best] - d, hi)),
        }
        for name, d in draws.items()
        if name != best
    }
    return out
