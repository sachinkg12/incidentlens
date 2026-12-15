"""At-risk population: which incidents are still open at the window's decision point.

An incident is *at risk* at window k if none of its first k events has reached a terminal
state (Resolved/Closed). For those, difficulty is genuinely a forecast rather than an
already-observed outcome. Computed only from within-window info -> no leakage.
"""
from __future__ import annotations

import pandas as pd

from ..data.loader import RawIncidentEventLog


def at_risk_mask(raw: RawIncidentEventLog, k: int, terminal_states) -> pd.Series:
    ev = raw.events
    if "incident_state" not in ev.columns:
        # Cannot determine terminal state -> treat all as at-risk.
        ids = ev["incident_id"].drop_duplicates()
        return pd.Series(True, index=ids)
    win = ev[ev["event_idx"] < k]
    terminal = set(terminal_states)
    reached_terminal = (
        win.assign(_term=win["incident_state"].isin(terminal))
        .groupby("incident_id", sort=False)["_term"]
        .any()
    )
    return ~reached_terminal
