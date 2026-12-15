"""Operational triage policy: turn risk scores into low/medium/high bands and score the action."""
from __future__ import annotations

import numpy as np


def triage_report(y_true, y_prob, low: float, high: float) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    pos = int(y_true.sum())

    high_mask = y_prob >= high
    med_mask = (y_prob >= low) & (y_prob < high)
    low_mask = y_prob < low

    escalated = high_mask  # "high" band routes to senior/escalation queue
    n_esc = int(escalated.sum())
    captured = int(y_true[escalated].sum())

    return {
        "low_threshold": low,
        "high_threshold": high,
        "pct_low": float(low_mask.mean()),
        "pct_medium": float(med_mask.mean()),
        "pct_high": float(high_mask.mean()),
        "pct_escalated": float(n_esc / n) if n else 0.0,
        "difficult_captured": float(captured / pos) if pos else float("nan"),
        "false_escalation_rate": float((n_esc - captured) / n_esc) if n_esc else float("nan"),
        "missed_difficult_rate": float((pos - captured) / pos) if pos else float("nan"),
    }
