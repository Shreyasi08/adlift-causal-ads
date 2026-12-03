"""Covariate balance diagnostics for randomized experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd


def standardized_mean_difference(x_treat: np.ndarray, x_ctrl: np.ndarray) -> float:
    """SMD = (mean_t - mean_c) / sqrt((var_t + var_c) / 2). Returns 0 if both variances are 0."""
    x_treat, x_ctrl = np.asarray(x_treat, float), np.asarray(x_ctrl, float)
    pooled = np.sqrt((x_treat.var(ddof=1) + x_ctrl.var(ddof=1)) / 2)
    return 0.0 if pooled == 0 else float((x_treat.mean() - x_ctrl.mean()) / pooled)


def balance_table(
    df: pd.DataFrame, covariates: list[str], treatment_col: str = "treatment"
) -> pd.DataFrame:
    """SMD for each covariate; categorical columns are expanded to one row per level."""
    t = df[treatment_col].to_numpy() == 1
    rows = []
    for col in covariates:
        s = df[col]
        if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object:
            for level in pd.unique(s):
                x = (s == level).to_numpy(float)
                rows.append(
                    {
                        "covariate": f"{col}={level}",
                        "smd": standardized_mean_difference(x[t], x[~t]),
                    }
                )
        else:
            x = s.to_numpy(float)
            rows.append({"covariate": col, "smd": standardized_mean_difference(x[t], x[~t])})
    return pd.DataFrame(rows)
