"""Availability and eligibility checks for the INCIDENTLENS retrospective audit.

These helpers deliberately separate a recorded prefix from an opening-time
observation, and an unobserved long-duration outcome from a threshold already
crossed. Completion times are for label-availability filtering, never features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def completion_times(raw, facts: pd.DataFrame) -> pd.Series:
    """Conservatively mature a label only after every recorded outcome/update."""
    g = raw.events.groupby("incident_id", sort=False)
    cols = [g["sys_updated_at"].max(), facts["resolved_at"]]
    if "closed_at" in raw.events:
        cols.append(g["closed_at"].max())
    result = pd.concat(cols, axis=1).max(axis=1)
    return result.where(facts["resolved_at"].notna())


def prefix_status(raw, facts: pd.DataFrame, k: int, terminal_states) -> pd.DataFrame:
    """Require an actual kth event; do not pad completed short traces."""
    ev = raw.events
    win = ev[ev["event_idx"] < k]
    at = ev[ev["event_idx"] == k - 1].set_index("incident_id")["sys_updated_at"]
    seen_terminal = win["incident_state"].isin(terminal_states).groupby(win["incident_id"]).any()
    out = pd.DataFrame(index=facts.index)
    out["opened_at"] = facts["opened_at"]
    out["supported"] = facts["n_events"].ge(k) & at.reindex(facts.index).notna()
    out["decision_at"] = at.reindex(facts.index)
    out["elapsed_hours"] = (out["decision_at"] - facts["opened_at"]).dt.total_seconds() / 3600
    out["terminal_seen"] = seen_terminal.reindex(facts.index).fillna(True).astype(bool)
    out["record_nonterminal_supported"] = out["supported"] & ~out["terminal_seen"] & out["elapsed_hours"].ge(0)
    out["resolved_before_decision"] = facts["resolved_at"].lt(out["decision_at"])
    out["resolution_tied"] = facts["resolved_at"].eq(out["decision_at"])
    # Offline endpoint adjudication, not an input feature. A terminal-state
    # label can lag actual resolution; equal timestamps are conservatively
    # excluded because their within-timestamp order is unobserved.
    out["unresolved_at_decision"] = facts["resolved_at"].gt(out["decision_at"])
    out["open_supported"] = out["record_nonterminal_supported"] & out["unresolved_at_decision"]
    return out


def eligible_before_threshold(status: pd.DataFrame, threshold_hours: float) -> pd.Series:
    """At a nonterminal prefix, forecast crossing a threshold strictly later."""
    return status["open_supported"] & status["elapsed_hours"].le(threshold_hours)


def purged_train_ids(facts: pd.DataFrame, completed: pd.Series, cutoff) -> pd.Index:
    valid_duration = facts["resolution_hours"].gt(0) & np.isfinite(facts["resolution_hours"])
    mask = facts["opened_at"].lt(cutoff) & completed.lt(cutoff) & valid_duration
    return facts.index[mask]


def causal_arrivals(available_at: pd.Series, query_at: pd.Series) -> pd.Series:
    """Count records observable in [query-hour start, query timestamp].

    Callers must supply actual record-availability times (e.g. sys_created_at),
    not backdatable user opening times. Tied timestamps are simultaneous.
    The corrected paper protocol omits arrival/workload features altogether
    because comparable availability times are not verified for every log.
    """
    times = np.sort(available_at.dropna().to_numpy())
    count = (np.searchsorted(times, query_at.to_numpy(), side="right")
             - np.searchsorted(times, query_at.dt.floor("h").to_numpy(), side="left")).astype(float)
    count[query_at.isna().to_numpy()] = np.nan
    return pd.Series(count, index=query_at.index, name="arrivals_observed_at_query")
