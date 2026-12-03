"""Sample ratio mismatch (SRM) checks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chisquare


def srm_test(
    n_treatment: int, n_control: int, expected_treatment_share: float = 0.5, alpha: float = 0.001
) -> dict[str, Any]:
    """Chi-square goodness-of-fit test of observed arm counts vs the designed split."""
    n = n_treatment + n_control
    expected = [n * expected_treatment_share, n * (1 - expected_treatment_share)]
    res = chisquare([n_treatment, n_control], expected)
    return {
        "n_treatment": int(n_treatment),
        "n_control": int(n_control),
        "treatment_share": n_treatment / n,
        "chi2": float(res.statistic),
        "p_value": float(res.pvalue),
        "passed": bool(res.pvalue >= alpha),
    }


def srm_by_group(
    df: pd.DataFrame,
    group_col: str,
    treatment_col: str = "treatment",
    expected_treatment_share: float = 0.5,
    alpha: float = 0.001,
) -> pd.DataFrame:
    """SRM test within each level of ``group_col`` (a pre-treatment attribute)."""
    rows = []
    for level, g in df.groupby(group_col, observed=True):
        nt = int(np.sum(g[treatment_col] == 1))
        rows.append(
            {group_col: str(level), **srm_test(nt, len(g) - nt, expected_treatment_share, alpha)}
        )
    return pd.DataFrame(rows)
