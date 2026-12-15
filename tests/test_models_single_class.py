"""Models must survive single-class train splits (rare labels on some datasets) — no crash,
return a constant probability equal to the class prior."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from incidentlens.models.registry import PriorityOnlyBaseline, SklearnModel, build_models


def _X(n=20, d=3, seed=0):
    return np.random.RandomState(seed).randn(n, d)


def test_sklearn_model_single_class_all_negative():
    X, y = _X(), np.zeros(20, dtype=int)
    m = SklearnModel(LogisticRegression()).fit(X, y, feature_names=["a", "b", "c"])
    p = m.predict_proba(X)
    assert p.shape == (20,) and np.allclose(p, 0.0)


def test_sklearn_model_single_class_all_positive():
    X, y = _X(), np.ones(20, dtype=int)
    m = SklearnModel(LogisticRegression()).fit(X, y, feature_names=["a", "b", "c"])
    assert np.allclose(m.predict_proba(X), 1.0)


def test_priority_only_single_class_no_crash():
    X, y = _X(n=20, d=2), np.ones(20, dtype=int)
    m = PriorityOnlyBaseline().fit(X, y, feature_names=["priority_0=x", "other"])
    p = m.predict_proba(X)
    assert p.shape == (20,) and np.allclose(p, 1.0)


def test_two_class_still_learns():
    X = _X(n=60, d=2)
    y = (X[:, 0] > 0).astype(int)  # separable
    m = SklearnModel(LogisticRegression()).fit(X, y, feature_names=["a", "b"])
    p = m.predict_proba(X)
    # ranks positives above negatives
    assert p[y == 1].mean() > p[y == 0].mean()
