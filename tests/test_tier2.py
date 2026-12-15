"""Tier-2: congestion features (leakage-safe), calibration metrics, DeLong test."""
from __future__ import annotations

import numpy as np

from incidentlens.evaluation.calibration import expected_calibration_error, isotonic_calibrate
from incidentlens.evaluation.stats import delong_roc_test
from incidentlens.features.workload import congestion_features
from incidentlens.labels.difficulty import build_incident_facts


def test_congestion_is_leakage_safe_and_sane(synthetic_raw):
    facts = build_incident_facts(synthetic_raw)
    cong = congestion_features(synthetic_raw, facts)
    assert set(["concurrent_open_at_open", "group_backlog_at_open", "arrivals_same_hour"]).issubset(cong.columns)
    # counts are non-negative and finite
    assert (cong["concurrent_open_at_open"] >= 0).all()
    assert np.isfinite(cong.to_numpy(dtype=float)).all()


def test_congestion_reads_no_future():
    """The first incident (earliest open) sees nobody open before it -> concurrent == 0."""
    import pandas as pd
    from incidentlens.data.loader import RawIncidentEventLog
    rows = []
    for i, day in enumerate([1, 2, 3]):
        rows.append({"incident_id": f"X{i}", "event_idx": 0,
                     "opened_at": pd.Timestamp(f"2020-01-{day:02d} 08:00"),
                     "resolved_at": pd.Timestamp(f"2020-01-{day:02d} 09:00"),  # resolves in 1h
                     "assignment_group": "g", "sys_updated_at": pd.Timestamp(f"2020-01-{day:02d} 08:00")})
    ev = pd.DataFrame(rows)
    raw = RawIncidentEventLog(ev, "s", "h", {}, 3, 3)
    facts = build_incident_facts(raw)
    cong = congestion_features(raw, facts)
    # each incident resolves before the next opens -> nobody concurrent
    assert cong.loc["X0", "concurrent_open_at_open"] == 0
    assert cong.loc["X2", "concurrent_open_at_open"] == 0


def test_isotonic_improves_or_holds_calibration():
    rng = np.random.default_rng(0)
    n = 2000
    y = (rng.random(n) < 0.3).astype(int)
    # miscalibrated scores: squashed toward 0.5
    p = 0.5 + (y - 0.5) * 0.3 + rng.normal(0, 0.1, n)
    p = np.clip(p, 0, 1)
    half = n // 2
    ece_before = expected_calibration_error(y[half:], p[half:])
    p_cal = isotonic_calibrate(p[:half], y[:half], p[half:])
    ece_after = expected_calibration_error(y[half:], p_cal)
    assert ece_after <= ece_before + 0.02  # calibration should not worsen materially


def test_arrival_burst_excludes_later_arrivals_in_same_hour():
    import pandas as pd
    from incidentlens.data.loader import RawIncidentEventLog

    ev = pd.DataFrame({
        "incident_id": ["a", "b", "c", "d"], "event_idx": [0] * 4,
        "opened_at": pd.to_datetime(["2020-01-01 08:05", "2020-01-01 08:20",
                                      "2020-01-01 08:50", "2020-01-01 09:01"]),
        "resolved_at": pd.to_datetime(["2020-01-02"] * 4),
        "assignment_group": ["g"] * 4,
    })
    ev["sys_updated_at"] = ev["opened_at"]
    raw = RawIncidentEventLog(ev, "synthetic", "hash", {}, 4, 4)
    actual = congestion_features(raw, build_incident_facts(raw))
    assert actual["arrivals_same_hour"].tolist() == [1, 2, 3, 1]
    # Removing a later arrival must not change an earlier prediction's inputs.
    prefix = RawIncidentEventLog(ev.iloc[:2], "synthetic", "hash", {}, 2, 2)
    truncated = congestion_features(prefix, build_incident_facts(prefix))
    assert actual.loc["a", "arrivals_same_hour"] == truncated.loc["a", "arrivals_same_hour"]
    assert actual.loc["b", "arrivals_same_hour"] == truncated.loc["b", "arrivals_same_hour"]


def test_delong_identical_scores_not_significant():
    rng = np.random.default_rng(3)
    y = (rng.random(300) < 0.4).astype(int)
    p = np.clip(y * 0.4 + rng.random(300) * 0.6, 0, 1)
    out = delong_roc_test(y, p, p.copy())
    assert out["p_value"] > 0.05  # identical -> cannot reject equality


def test_workload_arrivals_respect_system_creation_for_backdated_records():
    import pandas as pd
    from incidentlens.data.loader import RawIncidentEventLog
    ev = pd.DataFrame({"incident_id": ["a", "b"], "event_idx": [0, 0],
        "opened_at": pd.to_datetime(["2020-01-01 08:00"] * 2),
        "sys_created_at": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 08:30"]),
        "sys_updated_at": pd.to_datetime(["2020-01-01 08:05", "2020-01-01 08:30"]),
        "resolved_at": pd.to_datetime(["2020-01-02"] * 2), "assignment_group": ["g", "g"]})
    raw = RawIncidentEventLog(ev, "synthetic", "hash", {}, 2, 2)
    counts = congestion_features(raw, build_incident_facts(raw))["arrivals_same_hour"]
    assert counts.loc["a"] == 1
    assert counts.loc["b"] == 2
