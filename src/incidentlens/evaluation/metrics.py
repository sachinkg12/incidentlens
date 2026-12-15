"""Threshold-independent + operating-point metrics. AUPRC is the headline (minority class)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _safe(fn, *a, **k):
    try:
        return float(fn(*a, **k))
    except Exception:
        return float("nan")


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    from .calibration import expected_calibration_error
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    single_class = len(np.unique(y_true)) < 2
    return {
        "ece": expected_calibration_error(y_true, y_prob),
        "auroc": float("nan") if single_class else _safe(roc_auc_score, y_true, y_prob),
        "auprc": float("nan") if single_class else _safe(average_precision_score, y_true, y_prob),
        "f1": _safe(f1_score, y_true, y_pred, zero_division=0),
        "precision": _safe(precision_score, y_true, y_pred, zero_division=0),
        "recall": _safe(recall_score, y_true, y_pred, zero_division=0),
        "balanced_accuracy": _safe(balanced_accuracy_score, y_true, y_pred),
        "brier": _safe(brier_score_loss, y_true, y_prob),
        "positive_rate": float(y_true.mean()),
        "n": int(len(y_true)),
    }


def recall_at_budget(y_true, y_prob, budget: float) -> float:
    """Fraction of positives captured if we escalate the top `budget` share by risk."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n_esc = max(1, int(round(len(y_prob) * budget)))
    top = np.argsort(-y_prob)[:n_esc]
    pos = int(y_true.sum())
    return float(y_true[top].sum() / pos) if pos else float("nan")


def bootstrap_ci(y_true, y_prob, metric_fn, n_samples: int, seed: int, level: float = 0.95):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_samples):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(metric_fn(y_true[idx], y_prob[idx]))
    if not vals:
        return (float("nan"), float("nan"))
    lo = (1 - level) / 2 * 100
    return (float(np.percentile(vals, lo)), float(np.percentile(vals, 100 - lo)))
