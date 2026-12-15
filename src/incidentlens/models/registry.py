"""Model registry. Every model implements:

    fit(X, y, feature_names) -> self
    predict_proba(X) -> np.ndarray   # P(positive) as 1-D array
    importances(feature_names) -> dict | None

Lightweight, CPU-only, deterministic. gradient_boosting uses XGBoost when importable,
otherwise sklearn HistGradientBoostingClassifier (same story, no extra deps on py3.14).
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:  # optional
    from xgboost import XGBClassifier  # type: ignore
    _HAS_XGB = True
except Exception:  # pragma: no cover
    _HAS_XGB = False


def _balanced_sample_weight(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=int)
    n = len(y)
    pos = max(int(y.sum()), 1)
    neg = max(n - pos, 1)
    w_pos, w_neg = n / (2 * pos), n / (2 * neg)
    return np.where(y == 1, w_pos, w_neg)


class MajorityBaseline:
    def fit(self, X, y, feature_names=None):
        self.prior_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        return np.full(len(X), self.prior_)

    def importances(self, feature_names):
        return None


class PriorityOnlyBaseline:
    """Logistic on ONLY the priority one-hot columns — the 'does ML beat the ITSM rule?' baseline."""

    def fit(self, X, y, feature_names=None):
        self.cols_ = [i for i, n in enumerate(feature_names or []) if n.startswith("priority_0=")]
        if not self.cols_ or len(np.unique(y)) < 2:  # no priority cols or single-class -> majority
            self.fallback_ = MajorityBaseline().fit(X, y)
            return self
        self.fallback_ = None
        self.clf_ = LogisticRegression(max_iter=1000, class_weight="balanced")
        self.clf_.fit(X[:, self.cols_], y)
        return self

    def predict_proba(self, X):
        if self.fallback_ is not None:
            return self.fallback_.predict_proba(X)
        return self.clf_.predict_proba(X[:, self.cols_])[:, 1]

    def importances(self, feature_names):
        return None


class SklearnModel:
    def __init__(self, estimator, needs_sample_weight=False):
        self.estimator = estimator
        self.needs_sample_weight = needs_sample_weight

    def fit(self, X, y, feature_names=None):
        self.feature_names_ = list(feature_names or [])
        self.single_ = None
        if len(np.unique(y)) < 2:  # a split with only one class -> constant predictor
            self.single_ = float(np.asarray(y).mean())
            return self
        if self.needs_sample_weight:
            self.estimator.fit(X, y, sample_weight=_balanced_sample_weight(y))
        else:
            self.estimator.fit(X, y)
        return self

    def predict_proba(self, X):
        if getattr(self, "single_", None) is not None:
            return np.full(len(X), self.single_)
        return self.estimator.predict_proba(X)[:, 1]

    def importances(self, feature_names):
        est = self.estimator
        base = est.steps[-1][1] if hasattr(est, "steps") else est
        if hasattr(base, "feature_importances_"):
            vals = base.feature_importances_
        elif hasattr(base, "coef_"):
            vals = np.abs(base.coef_).ravel()
        else:
            return None
        return dict(zip(feature_names, (float(v) for v in vals)))


def build_models(config: dict) -> dict[str, object]:
    hp = config["models"].get("hyperparameters", {})
    seed = config["split"]["seed"]
    factories = {
        "majority_baseline": lambda: MajorityBaseline(),
        "priority_only_baseline": lambda: PriorityOnlyBaseline(),
        "logistic_regression": lambda: SklearnModel(
            make_pipeline(StandardScaler(), LogisticRegression(**hp.get("logistic_regression", {"max_iter": 1000, "class_weight": "balanced"})))
        ),
        "random_forest": lambda: SklearnModel(
            RandomForestClassifier(**hp.get("random_forest", {"n_estimators": 300, "class_weight": "balanced", "random_state": seed, "n_jobs": -1}))
        ),
        "gradient_boosting": lambda: _gradient_boosting(hp, seed),
    }
    return {name: factories[name]() for name in config["models"]["enabled"] if name in factories}


def _gradient_boosting(hp: dict, seed: int):
    params = hp.get("gradient_boosting", {"learning_rate": 0.05, "max_depth": 4, "random_state": seed})
    if _HAS_XGB:
        return SklearnModel(XGBClassifier(
            n_estimators=300, learning_rate=params.get("learning_rate", 0.05),
            max_depth=params.get("max_depth", 4), subsample=0.9, colsample_bytree=0.9,
            eval_metric="logloss", random_state=seed, n_jobs=-1,
        ), needs_sample_weight=True)
    return SklearnModel(HistGradientBoostingClassifier(
        learning_rate=params.get("learning_rate", 0.05),
        max_depth=params.get("max_depth", 4), max_iter=300, random_state=seed,
    ), needs_sample_weight=True)


def gradient_boosting_backend() -> str:
    return "xgboost" if _HAS_XGB else "sklearn_histgb"
