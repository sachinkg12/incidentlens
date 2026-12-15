"""First-k snapshot features must use ONLY the first k events, never terminal values."""
from __future__ import annotations

from incidentlens.features.builder import build_snapshot_features


def test_window_uses_only_first_k_events(synthetic_raw, base_config):
    # Incident I04 has 5 events (1 + 4%5). Check the observed-event count per window.
    for k in (1, 2, 3, 5):
        feats = build_snapshot_features(synthetic_raw, k, base_config)
        n_obs = feats.loc["I04", "n_events_observed"]
        assert n_obs == min(k, 5)


def test_accumulating_counter_snapshotted_at_boundary_not_terminal(synthetic_raw, base_config):
    # I04 reassignment_count sequence is [0,1,2,3,4]; value at event k-1 must be k-1.
    for k in (1, 2, 3, 5):
        feats = build_snapshot_features(synthetic_raw, k, base_config)
        assert feats.loc["I04", "reassignment_count_at_k"] == float(k - 1)


def test_short_incident_is_capped_by_its_length(synthetic_raw, base_config):
    # I00 has 1 event; even at k=5 it only ever observes 1.
    feats = build_snapshot_features(synthetic_raw, 5, base_config)
    assert feats.loc["I00", "n_events_observed"] == 1
    assert feats.loc["I00", "reassignment_count_at_k"] == 0.0


def test_every_incident_present_in_each_window(synthetic_raw, base_config):
    for k in (1, 2, 3, 5):
        feats = build_snapshot_features(synthetic_raw, k, base_config)
        assert len(feats) == synthetic_raw.n_incidents


def test_static_first_event_features_are_stable_across_k(synthetic_raw, base_config):
    # priority_0 is taken from the first event and must not change with the window.
    f1 = build_snapshot_features(synthetic_raw, 1, base_config)
    f5 = build_snapshot_features(synthetic_raw, 5, base_config)
    assert (f1["priority_0"] == f5["priority_0"]).all()
