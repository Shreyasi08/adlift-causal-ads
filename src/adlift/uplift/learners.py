"""CATE learners: S-, T- and X-learner with LightGBM base models, and an EconML causal forest.

Own meta-learner implementations (small, transparent, unit-tested) are used instead of
causalml's so the exact estimator is visible. All learners share ``fit(X, t, y)`` and
``predict(X) -> tau_hat`` and assume a randomized experiment with constant propensity.

* S-learner: one classifier mu(x, t); tau(x) = mu(x, 1) - mu(x, 0). Regularization tends to
  shrink tau towards 0 when the effect is small relative to the outcome signal.
* T-learner: separate mu1, mu0; tau = mu1 - mu0. Two noisy fits, so tau is noisy.
* X-learner (Kunzel et al. 2019): impute individual effects with the *other* arm's model
  (D1 = y - mu0(x) on treated, D0 = mu1(x) - y on controls), regress them on x, and combine
  tau = e * tau0 + (1 - e) * tau1. Each imputation uses a model that never saw that unit,
  so no extra cross-fitting is needed.
* Causal forest: EconML ``CausalForestDML`` (honest trees, cross-fitted outcome model,
  known propensity via a prior-only treatment model).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor


def feature_matrix(
    df: pd.DataFrame, categorical: list[str], numeric: list[str]
) -> tuple[np.ndarray, list[str]]:
    """One-hot encode categoricals, append numerics; returns (float32 matrix, column names)."""
    parts = [df[numeric].astype(np.float32)]
    for c in categorical:
        parts.append(pd.get_dummies(df[c].astype(str), prefix=c, dtype=np.float32))
    X = pd.concat(parts, axis=1)
    return X.to_numpy(np.float32), list(X.columns)


class SLearner:
    """Single model with the treatment indicator as a feature."""

    name = "S-learner"

    def __init__(self, params: dict[str, Any], seed: int) -> None:
        self.model = LGBMClassifier(**params, random_state=seed)

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> SLearner:
        self.model.fit(np.column_stack([X, t]), y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        ones, zeros = np.ones(len(X)), np.zeros(len(X))
        p1 = self.model.predict_proba(np.column_stack([X, ones]))[:, 1]
        p0 = self.model.predict_proba(np.column_stack([X, zeros]))[:, 1]
        return p1 - p0


class TLearner:
    """Separate outcome models per arm."""

    name = "T-learner"

    def __init__(self, params: dict[str, Any], seed: int) -> None:
        self.m1 = LGBMClassifier(**params, random_state=seed)
        self.m0 = LGBMClassifier(**params, random_state=seed + 1)

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> TLearner:
        t = np.asarray(t).astype(bool)
        self.m1.fit(X[t], y[t])
        self.m0.fit(X[~t], y[~t])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.m1.predict_proba(X)[:, 1] - self.m0.predict_proba(X)[:, 1]


class XLearner:
    """X-learner with constant propensity (randomized experiment)."""

    name = "X-learner"

    def __init__(self, params: dict[str, Any], seed: int) -> None:
        self.t = TLearner(params, seed)
        reg = {k: v for k, v in params.items() if k != "objective"}
        self.tau1 = LGBMRegressor(**reg, random_state=seed + 2)
        self.tau0 = LGBMRegressor(**reg, random_state=seed + 3)
        self.e = 0.5

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> XLearner:
        t = np.asarray(t).astype(bool)
        y = np.asarray(y, float)
        self.t.fit(X, t, y)
        d1 = y[t] - self.t.m0.predict_proba(X[t])[:, 1]
        d0 = self.t.m1.predict_proba(X[~t])[:, 1] - y[~t]
        self.tau1.fit(X[t], d1)
        self.tau0.fit(X[~t], d0)
        self.e = float(t.mean())
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.e * self.tau0.predict(X) + (1 - self.e) * self.tau1.predict(X)


class CausalForest:
    """EconML CausalForestDML with a LightGBM outcome model and known propensity."""

    name = "Causal forest"

    def __init__(self, params: dict[str, Any], cf: dict[str, Any], seed: int) -> None:
        from econml.dml import CausalForestDML
        from sklearn.dummy import DummyClassifier

        reg = {k: v for k, v in params.items() if k != "objective"}
        self.model = CausalForestDML(
            model_y=LGBMRegressor(**reg, random_state=seed),
            model_t=DummyClassifier(strategy="prior"),
            discrete_treatment=True,
            cv=cf["cv"],
            n_estimators=cf["n_estimators"],
            min_samples_leaf=cf["min_samples_leaf"],
            max_samples=cf["max_samples"],
            random_state=seed,
            n_jobs=-1,
        )

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> CausalForest:
        self.model.fit(np.asarray(y, float), np.asarray(t).astype(int), X=X)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.effect(X)).ravel()

    @property
    def feature_importances_(self) -> np.ndarray:
        return np.asarray(self.model.feature_importances_)


def make_learner(name: str, ucfg: dict[str, Any], seed: int) -> Any:
    """Build a learner from its config name (s, t, x, causal_forest)."""
    p = ucfg["lgbm"]
    return {
        "s": lambda: SLearner(p, seed),
        "t": lambda: TLearner(p, seed),
        "x": lambda: XLearner(p, seed),
        "causal_forest": lambda: CausalForest(p, ucfg["causal_forest"], seed),
    }[name]()
