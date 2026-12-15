"""Leakage guard — the single most important correctness gate (REQUIREMENTS.md §4)."""
from __future__ import annotations

import pytest

from incidentlens.features.builder import (
    _windowed_columns_used,
    build_snapshot_features,
    make_encoder,
)
from incidentlens.features.leakage import (
    OUTCOME_FEATURES,
    assert_no_outcome_features,
    excluded_features_for,
)


def test_assert_no_outcome_features_raises_on_outcome():
    with pytest.raises(AssertionError):
        assert_no_outcome_features(["open_hour", "resolved_at", "category=Software"])


def test_assert_no_outcome_features_passes_on_clean_names():
    assert_no_outcome_features(["open_hour", "priority_0=1 - Critical", "n_events_observed"])


def test_builder_never_reads_outcome_columns():
    # The set of raw columns the builder consumes must be disjoint from outcomes.
    assert OUTCOME_FEATURES.isdisjoint(_windowed_columns_used())


def test_priority_target_excludes_circular_features():
    excluded = excluded_features_for("high_priority")
    for base in ("impact_0", "urgency_0", "priority_0"):
        assert base in excluded


def test_difficult_inherits_union_of_reconstruction_exclusions():
    excluded = set(excluded_features_for("difficult_incident"))
    # union of the components' reconstruction features must be excluded
    for base in ("reassignment_count_at_k", "sys_mod_count_at_k",
                 "reopen_count_at_k", "n_events_observed", "priority_0"):
        assert base in excluded


def test_snapshot_features_contain_no_outcome_columns(synthetic_raw, base_config):
    feats = build_snapshot_features(synthetic_raw, k=5, config=base_config)
    for outcome in OUTCOME_FEATURES:
        assert outcome not in feats.columns
        assert f"{outcome}_0" not in feats.columns


def test_encoded_matrix_has_no_outcome_feature_names(synthetic_raw, base_config):
    feats = build_snapshot_features(synthetic_raw, k=5, config=base_config)
    enc = make_encoder(base_config).fit(feats)
    _, names = enc.transform(feats)
    assert_no_outcome_features(names)  # must not raise
