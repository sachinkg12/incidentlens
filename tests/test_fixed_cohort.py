"""Fixed-cohort invariants — the property that makes the decisive RQ2 DeLong valid.

The clean accrual test (pipeline._clean_rq2) holds population and the terminal label fixed and
varies only the window. Its validity rests on: (a) the fixed cohort = incidents still open at the
largest window, which therefore can never show a terminal state within the window (so latest_state
cannot leak resolution), and (b) the terminal label being window-independent. These tests guard
both against the class of bug the adversarial audit found (comparing a k=5 model to a k=1 label).
"""
from __future__ import annotations

import pandas as pd

from incidentlens.data.loader import RawIncidentEventLog
from incidentlens.features.population import at_risk_mask
from incidentlens.labels.difficulty import build_incident_facts, derive_labels

TERMINAL = ["Resolved", "Closed"]


def _log(spec: dict[str, list[str]]) -> RawIncidentEventLog:
    base = pd.Timestamp("2020-01-01")
    rows = []
    for inc, states in spec.items():
        for j, s in enumerate(states):
            rows.append({"incident_id": inc, "incident_state": s, "event_idx": j,
                         "opened_at": base, "sys_updated_at": base + pd.Timedelta(hours=j),
                         "resolved_at": base + pd.Timedelta(hours=len(states)),
                         "reassignment_count": float(j), "reopen_count": 0.0,
                         "priority": "3 - Moderate"})
    ev = pd.DataFrame(rows)
    return RawIncidentEventLog(ev, "s", "h", {}, ev["incident_id"].nunique(), len(ev))


def test_fixed_cohort_excludes_early_resolvers():
    raw = _log({"A": ["New", "Active", "Resolved"], "B": ["New"] + ["Active"] * 5})
    m = at_risk_mask(raw, 5, TERMINAL)
    assert set(m[m].index) == {"B"}  # A resolved within 5 events -> excluded; B still open -> kept


def test_fixed_cohort_members_never_terminal_within_window():
    raw = _log({"B": ["New"] + ["Active"] * 5,
                "C": ["New", "Active", "Resolved", "Active"],  # resolves then reopens early
                "D": ["New", "Active"]})
    cohort = at_risk_mask(raw, 5, TERMINAL)
    cohort = cohort[cohort].index
    win = raw.events[raw.events["event_idx"] < 5]
    for inc in cohort:
        states = win[win["incident_id"] == inc]["incident_state"]
        assert not states.isin(TERMINAL).any(), f"{inc} shows a terminal state within the window"


def test_terminal_label_is_window_independent():
    # The difficult label is defined on the complete incident; it must not depend on any window.
    raw = _log({f"I{i}": ["New"] + ["Active"] * (i % 4) for i in range(20)})
    facts = build_incident_facts(raw)
    lab = derive_labels(facts, facts.index, {"labels": {
        "long_resolution_percentile": 75, "high_reassignment_percentile": 75,
        "high_priority_prefixes": ["1", "2"]}}).labels["difficult_incident"]
    # a single value per incident, independent of k -> pairing it with any window's scores is valid
    assert lab.index.is_unique and lab.notna().all()
