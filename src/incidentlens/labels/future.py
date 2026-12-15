"""Future-horizon labels — a genuine forecast, defined strictly AFTER the decision point k.

At event k we know the incident's state so far; these labels describe what happens NEXT,
so early features cannot tautologically contain them (unlike terminal accumulator labels):

  future_reassignment : at least one MORE group change after event k
  future_escalation   : priority becomes MORE severe after event k
  future_long         : the incident stays open > H hours beyond event k
                        (never-resolved incidents count as long)
  future_difficult    : OR of the three

Labels legitimately read outcome fields (resolved_at, terminal counts) — features never do.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.loader import RawIncidentEventLog
from .difficulty import _priority_severity

FUTURE_TARGETS = ["future_difficult", "future_reassignment", "future_escalation", "future_long"]


def build_future_labels(raw: RawIncidentEventLog, k: int, config: dict, facts: pd.DataFrame) -> pd.DataFrame:
    ev = raw.events
    horizon_h = float(config["labels"].get("future_horizon_hours", 48))

    win = ev[ev["event_idx"] < k]
    after = ev[ev["event_idx"] >= k]
    gw = win.groupby("incident_id", sort=False)

    ts_at_k = gw["sys_updated_at"].max()
    reassign_at_k = gw["reassignment_count"].max() if "reassignment_count" in ev.columns else None
    sev = _priority_severity(ev["priority"]) if "priority" in ev.columns else None

    out = pd.DataFrame(index=facts.index)

    # future_reassignment: more group changes still to come.
    if reassign_at_k is not None:
        out["future_reassignment"] = (
            facts["terminal_reassignment"] > reassign_at_k.reindex(facts.index)
        ).fillna(False)

    # future_escalation: min severity after k is more severe (smaller) than within the window.
    if sev is not None:
        sev_in = _min_sev(win, sev)
        sev_after = _min_sev(after, sev)
        si = sev_in.reindex(facts.index)
        sa = sev_after.reindex(facts.index)
        out["future_escalation"] = (sa < si).fillna(False)

    # future_long: still open > H hours beyond event k (unresolved -> +inf -> long).
    remaining = (facts["resolved_at"] - ts_at_k.reindex(facts.index)).dt.total_seconds() / 3600.0
    remaining = remaining.where(facts["resolved_at"].notna(), np.inf)
    out["future_long"] = (remaining > horizon_h).fillna(False)

    present = [c for c in ["future_reassignment", "future_escalation", "future_long"] if c in out.columns]
    out["future_difficult"] = out[present].any(axis=1)
    return out


def _min_sev(events_subset: pd.DataFrame, sev: pd.Series) -> pd.Series:
    """Min priority severity over the given event subset, grouped by incident."""
    s = sev.loc[events_subset.index]
    return s.groupby(events_subset["incident_id"], sort=False).min()
