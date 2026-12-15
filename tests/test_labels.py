"""Label derivation: thresholds fit on TRAIN only; difficult = OR of components."""
from __future__ import annotations

import numpy as np

from incidentlens.labels.difficulty import build_incident_facts, derive_labels


def test_thresholds_are_fit_on_train_ids_only(synthetic_raw, base_config):
    facts = build_incident_facts(synthetic_raw)
    # Train = the 6 shortest-resolution incidents (I00..I05, resolution 10h..60h).
    train_ids = [f"I{i:02d}" for i in range(6)]
    res = derive_labels(facts, train_ids, base_config)
    thr = res.thresholds["long_resolution"]["value_hours"]
    train_res = facts.loc[train_ids, "resolution_hours"]
    # Threshold must equal the 75th percentile of TRAIN durations, not the full set.
    assert np.isclose(thr, np.percentile(train_res, 75))
    full_p75 = np.percentile(facts["resolution_hours"], 75)
    assert thr < full_p75  # train is the low-resolution half -> strictly smaller threshold


def test_high_reassignment_is_strict_greater_than(synthetic_raw, base_config):
    facts = build_incident_facts(synthetic_raw)
    res = derive_labels(facts, facts.index, base_config)
    thr = res.thresholds["high_reassignment"]["value"]
    labeled = res.labels["high_reassignment"]
    # No incident whose terminal reassignment equals the threshold may be positive.
    at_thr = facts["terminal_reassignment"] == thr
    assert not labeled[at_thr].any()


def test_high_priority_flags_severe_prefixes(synthetic_raw, base_config):
    facts = build_incident_facts(synthetic_raw)
    res = derive_labels(facts, facts.index, base_config)
    # Only I00 (1 - Critical) and I01 (2 - High) are severe by construction.
    positives = set(res.labels.index[res.labels["high_priority"]])
    assert positives == {"I00", "I01"}


def test_reopened_flags_terminal_reopen(synthetic_raw, base_config):
    facts = build_incident_facts(synthetic_raw)
    res = derive_labels(facts, facts.index, base_config)
    positives = set(res.labels.index[res.labels["reopened"]])
    assert positives == {"I11"}  # only I11 has a reopen event by construction


def test_difficult_is_or_of_components(synthetic_raw, base_config):
    facts = build_incident_facts(synthetic_raw)
    res = derive_labels(facts, facts.index, base_config)
    comps = [c for c in ("long_resolution", "high_reassignment", "high_priority", "reopened")
             if c in res.labels.columns]
    expected = res.labels[comps].any(axis=1)
    assert (res.labels["difficult_incident"] == expected).all()


def test_positive_rates_recorded(synthetic_raw, base_config):
    facts = build_incident_facts(synthetic_raw)
    res = derive_labels(facts, facts.index, base_config)
    for lbl in ("long_resolution", "difficult_incident"):
        assert "positive_rate" in res.thresholds[lbl]
        assert 0.0 <= res.thresholds[lbl]["positive_rate"] <= 1.0
