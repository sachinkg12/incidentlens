"""Opt-in end-to-end check against the real UCI CSV (skips if the file is absent).

Guards the verified dataset facts from DATA_SOURCES.md so a silent data swap is caught.
"""
from __future__ import annotations

import pytest

from incidentlens.data.loader import load_event_log
from incidentlens.features.builder import build_snapshot_features, make_encoder
from incidentlens.features.leakage import assert_no_outcome_features
from incidentlens.labels.difficulty import build_incident_facts, derive_labels


def test_real_csv_matches_verified_counts(real_csv_config):
    if real_csv_config is None:
        pytest.skip("real UCI CSV not present")
    raw = load_event_log(real_csv_config)
    assert raw.n_events == 141712
    assert raw.n_incidents == 24918
    assert raw.dataset_hash == (
        "fd184bbfd62329cfe093e99da2ea7071905f2ead91900b448eb2635870821bef"
    )


def test_real_csv_pipeline_stages_are_leakage_clean(real_csv_config):
    if real_csv_config is None:
        pytest.skip("real UCI CSV not present")
    raw = load_event_log(real_csv_config)
    facts = build_incident_facts(raw)
    labels = derive_labels(facts, facts.index, real_csv_config).labels
    assert 0.25 < labels["difficult_incident"].mean() < 0.45  # ~0.336 verified
    feats = build_snapshot_features(raw, k=1, config=real_csv_config)
    enc = make_encoder(real_csv_config).fit(feats)
    _, names = enc.transform(feats)
    assert_no_outcome_features(names)
