"""Probability calibration — makes the triage risk score trustworthy.

A "70% risk" band only means something if ~70% of those incidents are actually difficult.
Isotonic calibration is fit on VALIDATION and applied to TEST; ECE / reliability curve
quantify how well-calibrated the scores are before and after.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression


def isotonic_calibrate(p_val, y_val, p_test):
    """Fit isotonic on validation, return calibrated test probabilities."""
    p_val, y_val, p_test = map(lambda a: np.asarray(a, dtype=float), (p_val, y_val, p_test))
    if len(np.unique(y_val)) < 2:
        return p_test
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p_val, y_val)
    return iso.predict(p_test)


def expected_calibration_error(y_true, p, n_bins: int = 10) -> float:
    y_true, p = np.asarray(y_true, dtype=float), np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece, n = 0.0, len(p)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if mask.sum() == 0:
            continue
        ece += mask.sum() / n * abs(y_true[mask].mean() - p[mask].mean())
    return float(ece)


def reliability_curve(y_true, p, n_bins: int = 10) -> list[dict]:
    y_true, p = np.asarray(y_true, dtype=float), np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if mask.sum() == 0:
            continue
        rows.append({"bin_lo": float(lo), "bin_hi": float(hi),
                     "mean_predicted": float(p[mask].mean()),
                     "observed_rate": float(y_true[mask].mean()),
                     "count": int(mask.sum())})
    return rows
