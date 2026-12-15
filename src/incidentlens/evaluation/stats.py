"""Fast DeLong test for two correlated ROC AUCs on the SAME samples (Sun & Xu, 2014).

Used to test H0: AUROC(window a) == AUROC(window b) on the fixed cohort's shared test set.
A non-significant p-value supports the "flat / no accrual" claim.
"""
from __future__ import annotations

import numpy as np
import scipy.stats


def _midrank(x: np.ndarray) -> np.ndarray:
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def _fast_delong(preds_sorted: np.ndarray, m: int):
    n = preds_sorted.shape[1] - m
    pos, neg = preds_sorted[:, :m], preds_sorted[:, m:]
    k = preds_sorted.shape[0]
    tx = np.array([_midrank(pos[r]) for r in range(k)])
    ty = np.array([_midrank(neg[r]) for r in range(k)])
    tz = np.array([_midrank(preds_sorted[r]) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    return aucs, cov


def delong_roc_test(y_true, p1, p2) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    p1, p2 = np.asarray(p1, dtype=float), np.asarray(p2, dtype=float)
    if len(np.unique(y_true)) < 2:
        return {"auc1": float("nan"), "auc2": float("nan"), "p_value": float("nan")}
    order = np.argsort(-y_true)  # positives first
    m = int(y_true.sum())
    preds = np.vstack((p1, p2))[:, order]
    aucs, cov = _fast_delong(preds, m)
    L = np.array([[1.0, -1.0]])
    cov = np.atleast_2d(cov)
    var = float(np.ravel(L @ cov @ L.T)[0])
    if var <= 0:
        p = 1.0 if aucs[0] == aucs[1] else 0.0
    else:
        z = abs(aucs[0] - aucs[1]) / np.sqrt(var)
        p = float(2 * scipy.stats.norm.sf(z))
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "p_value": p}
