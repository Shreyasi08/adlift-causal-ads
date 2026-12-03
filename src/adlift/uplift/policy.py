"""Targeting policies and their incremental profit (vs. treating no one).

A policy pi(x) in {0, 1} decides who gets AI creatives. Incremental profit per population
viewer = E[pi * (value * tau(x) - cost(x))], where ``value`` is the revenue of one
incremental converter and ``cost`` the viewer's AI serving cost.

* :func:`estimated_policy_profit` evaluates a policy on held-out *experimental* data: within
  the targeted group, randomization makes the treated-minus-control difference in outcome
  rates an unbiased estimate of the group's average effect. No ground truth needed.
* :func:`true_policy_profit` plugs in a known tau (simulation only; the caller supplies it).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from adlift.uplift.evaluation import _order


def threshold_policy(tau_hat: np.ndarray, value: float, cost: np.ndarray) -> np.ndarray:
    """Treat a viewer when predicted incremental revenue exceeds their AI cost."""
    return np.asarray(tau_hat, float) * value > np.asarray(cost, float)


def top_fraction_policy(score: np.ndarray, fraction: float, seed: int = 0) -> np.ndarray:
    """Treat the top ``fraction`` of viewers by ``score``."""
    pi = np.zeros(len(score), bool)
    pi[_order(score, seed)[: int(round(fraction * len(score)))]] = True
    return pi


def estimated_policy_profit(
    pi: np.ndarray, y: np.ndarray, t: np.ndarray, value: float, cost: np.ndarray
) -> dict[str, float]:
    """Incremental profit per population viewer of policy ``pi``, estimated from an A/B test.

    profit = share_targeted * (rate_t - rate_c | targeted) * value - mean(pi * cost).
    The SE treats the targeted share and cost as fixed (they are known for every viewer).
    """
    pi, t, y = np.asarray(pi, bool), np.asarray(t).astype(bool), np.asarray(y, float)
    share = float(pi.mean())
    cost_pv = float(np.mean(pi * np.asarray(cost, float)))
    if share == 0:
        return {"share_targeted": 0.0, "profit_per_viewer": 0.0, "se": 0.0, "cost_per_viewer": 0.0}
    yt, yc = y[pi & t], y[pi & ~t]
    diff = yt.mean() - yc.mean()
    se = np.sqrt(yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc)) * share * value
    return {
        "share_targeted": share,
        "profit_per_viewer": float(share * diff * value - cost_pv),
        "se": float(se),
        "cost_per_viewer": cost_pv,
    }


def true_policy_profit(
    pi: np.ndarray, tau_true: np.ndarray, value: float, cost: np.ndarray
) -> float:
    """Incremental profit per population viewer of ``pi`` given the true effects."""
    pi = np.asarray(pi, bool)
    return float(np.mean(pi * (np.asarray(tau_true, float) * value - np.asarray(cost, float))))


def profit_curve(
    score: np.ndarray,
    value: float,
    cost: np.ndarray,
    fractions: np.ndarray,
    y: np.ndarray | None = None,
    t: np.ndarray | None = None,
    tau_true: np.ndarray | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Incremental profit per viewer when targeting the top fraction by ``score``.

    Estimated from (y, t) when given (with SE), and/or exact from ``tau_true`` when given.
    """
    o = _order(score, seed)
    n = len(o)
    cost = np.asarray(cost, float)
    out: dict[str, Any] = {"fraction": np.asarray(fractions, float)}
    k = np.round(out["fraction"] * n).astype(int)
    cum_cost = np.r_[0.0, np.cumsum(cost[o])][k] / n
    if tau_true is not None:
        cum_tau = np.r_[0.0, np.cumsum(np.asarray(tau_true, float)[o])][k] / n
        out["true_profit"] = cum_tau * value - cum_cost
    if y is not None and t is not None:
        ys, ts = np.asarray(y, float)[o], np.asarray(t).astype(bool)[o]

        def cs(a: np.ndarray) -> np.ndarray:
            return np.r_[0.0, np.cumsum(a)][k]

        n_t, n_c = cs(ts), cs(~ts)
        s_t, s_c = cs(ys * ts), cs(ys * ~ts)
        q_t, q_c = cs(ys**2 * ts), cs(ys**2 * ~ts)
        with np.errstate(divide="ignore", invalid="ignore"):
            m_t, m_c = s_t / n_t, s_c / n_c
            v_t = (q_t - n_t * m_t**2) / (n_t - 1) / n_t
            v_c = (q_c - n_c * m_c**2) / (n_c - 1) / n_c
        share = k / n
        ok = (n_t > 1) & (n_c > 1)
        out["estimated_profit"] = np.where(ok, share * (m_t - m_c) * value, 0.0) - cum_cost
        out["estimated_se"] = np.where(ok, np.sqrt(v_t + v_c) * share * value, 0.0)
    return out
