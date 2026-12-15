"""Shared test fixtures.

Unit tests run on a small deterministic synthetic event log (no dependency on the
44 MB UCI CSV). A separate opt-in integration test uses the real CSV when present.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from incidentlens.data.loader import RawIncidentEventLog  # noqa: E402

BASE = pd.Timestamp("2020-01-01 08:00")


def _incident_rows(i: int) -> list[dict]:
    """One incident 'I{i:02d}' with (1 + i%5) events; deterministic, no randomness."""
    iid = f"I{i:02d}"
    n_events = 1 + (i % 5)
    opened = BASE + pd.Timedelta(days=i)          # distinct -> temporal order == i
    # resolution spreads 10h..120h so the 75th percentile is non-degenerate
    resolved = opened + pd.Timedelta(hours=10 * (i + 1))
    severe = "1 - Critical" if i == 0 else ("2 - High" if i == 1 else "3 - Moderate")
    rows = []
    for j in range(n_events):
        rows.append({
            "incident_id": iid,
            "event_idx": j,
            "opened_at": opened,
            "sys_updated_at": opened + pd.Timedelta(hours=j),
            "sys_updated_by": f"user{j % 2}",
            "reassignment_count": float(j),        # cumulative 0,1,2,... -> terminal = n_events-1
            "reopen_count": float(1 if (i == 11 and j == n_events - 1) else 0),
            "sys_mod_count": float(j),
            "priority": severe,
            "impact": "2 - Medium",
            "urgency": "2 - Medium",
            "category": "Software",
            "subcategory": "Email",
            "assignment_group": f"grp{j}" if j < 2 else "grp1",  # change -> reassignment signal
            "contact_type": "Phone",
            "location": f"loc{i % 3}",
            "opened_by": f"opener{i % 4}",
            "caller_id": f"caller{i}",
            "cmdb_ci": f"ci{i % 5}",
            "u_symptom": "slow",
            "knowledge": "false",
            "notify": "Do Not Notify",
            "incident_state": "New" if j == 0 else "Active",
            "active": "true",
            "resolved_at": resolved,               # terminal outcome; label-only
        })
    return rows


@pytest.fixture
def synthetic_raw() -> RawIncidentEventLog:
    rows: list[dict] = []
    for i in range(40):  # enough incidents for a stratified 3-way split (>=2 per class per slice)
        rows.extend(_incident_rows(i))
    ev = pd.DataFrame(rows)
    # match loader post-conditions: sorted by (incident_id, event_idx), event_idx present
    ev = ev.sort_values(["incident_id", "event_idx"], kind="mergesort").reset_index(drop=True)
    ev["_orig_order"] = range(len(ev))
    return RawIncidentEventLog(
        events=ev,
        dataset_name="synthetic",
        dataset_hash="deadbeef",
        column_mapping={},
        n_incidents=int(ev["incident_id"].nunique()),
        n_events=int(len(ev)),
        meta={},
    )


@pytest.fixture
def base_config() -> dict:
    return {
        "labels": {
            "long_resolution_percentile": 75,
            "high_reassignment_percentile": 75,
            "high_priority_prefixes": ["1", "2"],
            "main_label": "difficult_incident",
            "circular_features_for_priority": ["impact", "urgency", "priority"],
        },
        "snapshots": {"windows": [1, 2, 3, 5]},
        "split": {
            "strategy": "temporal", "train_size": 0.70, "validation_size": 0.10,
            "test_size": 0.20, "stratify_by": "difficult_incident", "seed": 42,
        },
        "features": {
            "rare_level_min_count": 1,
            "high_cardinality_columns": ["caller_id", "cmdb_ci", "assignment_group",
                                         "opened_by", "location"],
        },
    }


@pytest.fixture
def real_csv_config():
    """Config pointing at the real UCI CSV, or None if it is not present."""
    csv = ROOT / "data" / "raw" / "incident_event_log.csv"
    if not csv.exists():
        return None
    import yaml
    cfg = yaml.safe_load((ROOT / "configs" / "experiment_default.yaml").read_text())
    cfg["dataset"]["path"] = str(csv)
    return cfg
