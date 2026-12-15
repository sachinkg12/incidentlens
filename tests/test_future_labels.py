"""Future-horizon labels must be strictly post-decision-point and monotone in k."""
from __future__ import annotations

from incidentlens.labels.difficulty import build_incident_facts
from incidentlens.labels.future import FUTURE_TARGETS, build_future_labels


def _cfg(base_config):
    base_config["labels"]["future_horizon_hours"] = 48
    return base_config


def test_future_reassignment_matches_definition(synthetic_raw, base_config):
    facts = build_incident_facts(synthetic_raw)
    lab = build_future_labels(synthetic_raw, k=1, config=_cfg(base_config), facts=facts)
    # synthetic: reassignment_count is cumulative 0..n-1; at k=1 the running count is 0,
    # so future_reassignment is True exactly for incidents with more than one event.
    n_events = synthetic_raw.events.groupby("incident_id").size()
    expected = (n_events > 1).reindex(lab.index)
    assert (lab["future_reassignment"] == expected).all()


def test_future_reassignment_monotone_nonincreasing_in_k(synthetic_raw, base_config):
    facts = build_incident_facts(synthetic_raw)
    prev = None
    for k in [1, 2, 3, 5]:
        lab = build_future_labels(synthetic_raw, k, _cfg(base_config), facts)["future_reassignment"]
        if prev is not None:
            # once no reassignments remain in the future, it cannot become True again later
            assert (lab.astype(int) <= prev.astype(int)).all()
        prev = lab


def test_future_difficult_is_or_of_components(synthetic_raw, base_config):
    facts = build_incident_facts(synthetic_raw)
    lab = build_future_labels(synthetic_raw, k=2, config=_cfg(base_config), facts=facts)
    components = [c for c in FUTURE_TARGETS if c != "future_difficult"]
    assert (lab["future_difficult"] == lab[components].any(axis=1)).all()


def test_unresolved_incident_counts_as_future_long(synthetic_raw, base_config):
    facts = build_incident_facts(synthetic_raw)
    # Force one incident to be unresolved (NaN resolved_at).
    ev = synthetic_raw.events
    victim = ev["incident_id"].iloc[0]
    ev.loc[ev["incident_id"] == victim, "resolved_at"] = None
    facts = build_incident_facts(synthetic_raw)
    lab = build_future_labels(synthetic_raw, k=1, config=_cfg(base_config), facts=facts)
    assert bool(lab.loc[victim, "future_long"]) is True
