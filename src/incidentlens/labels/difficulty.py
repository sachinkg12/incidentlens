"""Difficulty labels, derived on the COMPLETE incident.

Two-step, to keep threshold leakage out:
  1. build_incident_facts(raw)      -> per-incident terminal quantities (split-independent)
  2. derive_labels(facts, train_ids) -> boolean labels; percentile thresholds fit on TRAIN ids only

Labels:
  long_resolution   : resolution_hours  >  train p{long_resolution_percentile}
  high_reassignment : terminal reassign  >  train p{high_reassignment_percentile}   (strict >)
  high_priority     : incident ever reached priority prefix in {1,2}
  reopened          : terminal reopen_count > 0
  difficult_incident: OR of the available components above
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.loader import RawIncidentEventLog

COMPONENT_LABELS = ["long_resolution", "high_reassignment", "high_priority", "reopened"]


@dataclass
class LabelResult:
    labels: pd.DataFrame          # index=incident_id, bool columns + difficult_incident
    thresholds: dict              # effective thresholds + positive rates (for reporting/honesty)
    facts: pd.DataFrame           # per-incident terminal quantities


def _priority_severity(priority: pd.Series) -> pd.Series:
    """Map 'N - Label' -> integer N (lower = more severe). NaN -> +inf (unknown, not severe)."""
    num = priority.str.extract(r"^\s*(\d+)")[0]
    return pd.to_numeric(num, errors="coerce")


def build_incident_facts(raw: RawIncidentEventLog) -> pd.DataFrame:
    ev = raw.events
    g = ev.groupby("incident_id", sort=False)

    opened = g["opened_at"].min() if "opened_at" in ev.columns else pd.Series(dtype="datetime64[ns]")
    resolved = g["resolved_at"].max() if "resolved_at" in ev.columns else pd.Series(index=opened.index, dtype="datetime64[ns]")

    facts = pd.DataFrame(index=opened.index)
    facts["opened_at"] = opened
    facts["resolved_at"] = resolved
    facts["resolution_hours"] = (resolved - opened).dt.total_seconds() / 3600.0

    facts["terminal_reassignment"] = g["reassignment_count"].max() if "reassignment_count" in ev.columns else np.nan
    facts["terminal_reopen"] = g["reopen_count"].max() if "reopen_count" in ev.columns else np.nan

    if "priority" in ev.columns:
        sev = _priority_severity(ev["priority"])
        facts["min_priority_severity"] = sev.groupby(ev["incident_id"], sort=False).min()
    else:
        facts["min_priority_severity"] = np.nan

    facts["n_events"] = g.size()
    return facts


def derive_labels(facts: pd.DataFrame, train_ids, config: dict) -> LabelResult:
    lc = config["labels"]
    train_ids = pd.Index(train_ids)
    train = facts.loc[facts.index.intersection(train_ids)]

    labels = pd.DataFrame(index=facts.index)
    thresholds: dict = {}
    available = []

    # long_resolution — drop non-positive/NaN durations from threshold fitting.
    valid_res = facts["resolution_hours"].where(facts["resolution_hours"] > 0)
    train_res = train["resolution_hours"].where(train["resolution_hours"] > 0).dropna()
    if len(train_res) > 0:
        q = lc["long_resolution_percentile"]
        thr = float(np.percentile(train_res, q))
        labels["long_resolution"] = (valid_res > thr).fillna(False)
        thresholds["long_resolution"] = {"percentile": q, "value_hours": thr}
        available.append("long_resolution")

    # high_reassignment — strict > train percentile (distribution is very discrete).
    if facts["terminal_reassignment"].notna().any():
        q = lc["high_reassignment_percentile"]
        thr = float(np.percentile(train["terminal_reassignment"].dropna(), q))
        labels["high_reassignment"] = (facts["terminal_reassignment"] > thr).fillna(False)
        thresholds["high_reassignment"] = {"percentile": q, "value": thr}
        available.append("high_reassignment")

    # high_priority — ever reached prefix in {1,2}.
    if facts["min_priority_severity"].notna().any():
        prefixes = {int(p) for p in lc["high_priority_prefixes"]}
        labels["high_priority"] = facts["min_priority_severity"].isin(prefixes).fillna(False)
        thresholds["high_priority"] = {"severe_prefixes": sorted(prefixes)}
        available.append("high_priority")

    # reopened — terminal reopen_count > 0.
    if facts["terminal_reopen"].notna().any():
        labels["reopened"] = (facts["terminal_reopen"] > 0).fillna(False)
        thresholds["reopened"] = {"rule": "terminal_reopen_count > 0"}
        available.append("reopened")

    labels["difficult_incident"] = labels[available].any(axis=1)

    # Record positive rates for honesty (degenerate thresholds must be visible, not hidden).
    for lbl in available + ["difficult_incident"]:
        thresholds.setdefault(lbl, {})
        thresholds[lbl]["positive_rate"] = float(labels[lbl].mean())
        thresholds[lbl]["positive_count"] = int(labels[lbl].sum())

    return LabelResult(labels=labels, thresholds=thresholds, facts=facts)
