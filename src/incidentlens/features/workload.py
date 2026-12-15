"""Legacy reconstructed workload; excluded from the corrected INCIDENTLENS models.

Backlog uses final resolution timestamps and initial groups, so its operational
interpretation needs additional availability/reopening assumptions. Arrival
counts use system creation times (or first observed records) through the first
record's decision timestamp; backdated user opening times are not arrivals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.loader import RawIncidentEventLog


def _concurrent_open(open_ts: pd.Series, resolved_ts: pd.Series, at: pd.Series) -> np.ndarray:
    """For each time in `at`, count intervals [open, resolved) covering it (unresolved -> +inf)."""
    opened_sorted = np.sort(open_ts.dropna().to_numpy())
    res = resolved_ts.to_numpy()
    res = np.where(pd.isna(res), np.datetime64("2262-01-01"), res)  # unresolved -> far future
    resolved_sorted = np.sort(res)
    at_arr = at.to_numpy()
    opened_by = np.searchsorted(opened_sorted, at_arr, side="right")
    resolved_by = np.searchsorted(resolved_sorted, at_arr, side="right")
    return opened_by - resolved_by  # includes self (opened at T, resolves later): constant +1


def congestion_features(raw: RawIncidentEventLog, facts: pd.DataFrame) -> pd.DataFrame:
    ev = raw.events
    first = ev[ev["event_idx"] == 0].set_index("incident_id")
    opened = facts["opened_at"]
    resolved = facts["resolved_at"]

    out = pd.DataFrame(index=facts.index)

    # Global concurrent open incidents at T_i (minus self).
    out["concurrent_open_at_open"] = _concurrent_open(opened, resolved, opened.reindex(facts.index)) - 1

    # Backlog within i's initial assignment group. Incidents with a MISSING initial group
    # stay NaN (not a fabricated 0) so the encoder's missing-indicator can handle them.
    if "assignment_group" in first.columns:
        grp = first["assignment_group"].reindex(facts.index)
        backlog = pd.Series(np.nan, index=facts.index, dtype=float)
        df = pd.DataFrame({"opened": opened, "resolved": resolved, "grp": grp})
        for g, sub in df.groupby("grp"):  # groupby drops NaN groups -> they remain NaN
            vals = _concurrent_open(sub["opened"], sub["resolved"], sub["opened"]) - 1
            backlog.loc[sub.index] = vals
        out["group_backlog_at_open"] = backlog

    # Use system availability rather than a backdatable opening timestamp.
    # With no creation timestamp, the first observed record is conservative.
    if "sys_updated_at" not in first:
        raise ValueError("Arrival features require an observed decision timestamp")
    query = first["sys_updated_at"].reindex(facts.index)
    available = (first["sys_created_at"].reindex(facts.index).fillna(query)
                 if "sys_created_at" in first else query)
    observed_open = np.sort(available.dropna().to_numpy())
    hour_start = query.dt.floor("h").to_numpy()
    counts = (
        np.searchsorted(observed_open, query.to_numpy(), side="right")
        - np.searchsorted(observed_open, hour_start, side="left")
    ).astype(float)
    counts[pd.isna(query).to_numpy()] = np.nan
    out["arrivals_same_hour"] = counts

    return out


def add_congestion(feats: pd.DataFrame, congestion: pd.DataFrame) -> pd.DataFrame:
    return feats.join(congestion, how="left")
