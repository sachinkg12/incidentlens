import pandas as pd

from incidentlens.evaluation.forecast_audit import (
    causal_arrivals, completion_times, eligible_before_threshold, prefix_status, purged_train_ids,
)
from incidentlens.labels.difficulty import build_incident_facts


def test_actual_prefix_is_required_and_threshold_crossers_are_excluded(synthetic_raw):
    facts = build_incident_facts(synthetic_raw)
    status = prefix_status(synthetic_raw, facts, 5, ["Resolved", "Closed"])
    assert not status.loc["I00", "supported"]  # only one record; no fabricated event 5
    assert status.loc["I04", "supported"]
    assert not eligible_before_threshold(status, 3).loc["I04"]  # elapsed = 4 hours
    assert eligible_before_threshold(status, 4).loc["I04"]


def test_terminal_record_prevents_forecasting_even_before_duration_threshold(synthetic_raw):
    facts = build_incident_facts(synthetic_raw)
    synthetic_raw.events.loc[
        synthetic_raw.events.incident_id.eq("I04") & synthetic_raw.events.event_idx.eq(1),
        "incident_state",
    ] = "Resolved"
    status = prefix_status(synthetic_raw, facts, 3, ["Resolved", "Closed"])
    assert not eligible_before_threshold(status, 100).loc["I04"]


def test_training_requires_label_maturity_not_just_early_opening(synthetic_raw):
    facts = build_incident_facts(synthetic_raw)
    completed = completion_times(synthetic_raw, facts)
    cutoff = pd.Timestamp("2020-01-02 12:00")
    ids = purged_train_ids(facts, completed, cutoff)
    assert "I00" in ids
    assert facts.loc["I01", "opened_at"] < cutoff
    assert "I01" not in ids  # resolution occurs after cutoff


def test_later_record_delays_training_label_availability(synthetic_raw):
    facts = build_incident_facts(synthetic_raw)
    synthetic_raw.events.loc[synthetic_raw.events.incident_id.eq("I00"), "sys_updated_at"] = pd.Timestamp("2020-02-01")
    completed = completion_times(synthetic_raw, facts)
    assert completed.loc["I00"] == pd.Timestamp("2020-02-01")
    assert "I00" not in purged_train_ids(facts, completed, pd.Timestamp("2020-01-03"))


def test_resolution_timestamp_overrides_nonterminal_state_and_excludes_ties(synthetic_raw):
    facts = build_incident_facts(synthetic_raw)
    # I04 has five nonterminal records at elapsed 0,1,2,3,4 hours.
    facts.loc["I04", "resolved_at"] = facts.loc["I04", "opened_at"] + pd.Timedelta(hours=2)
    at_resolution = prefix_status(synthetic_raw, facts, 3, ["Resolved", "Closed"])
    later = prefix_status(synthetic_raw, facts, 5, ["Resolved", "Closed"])
    assert at_resolution.loc["I04", "record_nonterminal_supported"]
    assert at_resolution.loc["I04", "resolution_tied"]
    assert not at_resolution.loc["I04", "open_supported"]
    assert later.loc["I04", "resolved_before_decision"]
    assert not eligible_before_threshold(later, 100).loc["I04"]


def test_arrivals_do_not_include_backdated_records_created_after_prediction():
    # Both user opening times could be 08:00; only availability times count.
    available = pd.Series(pd.to_datetime(["2020-01-01 08:00", "2020-01-01 08:30"]))
    query = pd.Series(pd.to_datetime(["2020-01-01 08:10"]))
    assert causal_arrivals(available, query).iloc[0] == 1
    assert causal_arrivals(available.iloc[:1], query).iloc[0] == 1


def test_missing_observations_do_not_establish_group_changes():
    from incidentlens.features.builder import _n_changes
    assert _n_changes(pd.Series([float("nan"), float("nan")])) == 0
    assert _n_changes(pd.Series(["a", pd.NA, "b"], dtype="string")) == 0
    assert _n_changes(pd.Series(["a", "b", pd.NA, "b", "c"], dtype="string")) == 2


def test_primary_audit_omits_workload_and_outcome_features(synthetic_raw, base_config):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_incidentlens_audit import audit_feature_frame
    frame = audit_feature_frame(synthetic_raw, 5, base_config, "uci")
    assert not any("arrival" in c or "backlog" in c for c in frame)
    assert not {"resolved_at", "closed_at", "knowledge_0", "notify_0"}.intersection(frame.columns)


def test_adapter_group_counters_follow_the_same_unknown_value_policy():
    import importlib.util
    from pathlib import Path
    import warnings
    root = Path(__file__).resolve().parents[1]
    for name in ("adapt_bpic2013", "adapt_helpdesk"):
        with warnings.catch_warnings():
            spec = importlib.util.spec_from_file_location(name, root / "scripts" / (name + ".py"))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        assert module._running_changes(["a", float("nan"), float("nan"), "b", "c"]) == [0, 0, 0, 0, 1]
