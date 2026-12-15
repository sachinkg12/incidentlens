"""Load and clean the UCI incident event log into a tidy per-event DataFrame.

Responsibilities (only these):
  - read the CSV with a configurable column mapping,
  - normalise missing-value sentinels to NaN,
  - parse the timestamp columns,
  - order events within each incident deterministically.

It does NOT derive labels or features — those are downstream and must not see
terminal/outcome fields except where a label explicitly needs them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..utils.config import file_sha256

# Fields that are only meaningful at/after closure. Kept in the raw frame ONLY so
# label builders can read them; feature builders must never touch this set.
OUTCOME_FIELDS = {
    "resolved_at",
    "closed_at",
    "made_sla",
    "closed_code",
    "resolved_by",
}

TIMESTAMP_FIELDS = ["opened_at", "sys_created_at", "sys_updated_at", "resolved_at", "closed_at"]


@dataclass
class RawIncidentEventLog:
    events: pd.DataFrame          # one row per lifecycle event, ordered within incident
    dataset_name: str
    dataset_hash: str
    column_mapping: dict[str, str]
    n_incidents: int
    n_events: int
    meta: dict[str, Any] = field(default_factory=dict)


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def load_event_log(config: dict) -> RawIncidentEventLog:
    ds = config["dataset"]
    path = ds["path"]
    mapping = ds["column_mapping"]
    sentinels = set(ds.get("missing_sentinels", ["?", ""]))
    dt_format = ds.get("datetime_format")

    # Read everything as string first so sentinels are handled uniformly.
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)

    # Rename source columns -> canonical names via the mapping (value = source col).
    present = {canon: src for canon, src in mapping.items() if src in raw.columns}
    missing = {canon: src for canon, src in mapping.items() if src not in raw.columns}
    df = raw[list(present.values())].rename(columns={src: canon for canon, src in present.items()})

    # Normalise sentinels -> NaN everywhere.
    df = df.replace(list(sentinels), np.nan)

    # Parse timestamps.
    for col in TIMESTAMP_FIELDS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], format=dt_format, errors="coerce")

    # Numeric accumulating counters.
    for col in ["reassignment_count", "reopen_count", "sys_mod_count"]:
        if col in df.columns:
            df[col] = _to_numeric(df[col])

    if "incident_id" not in df.columns:
        raise ValueError("column_mapping must define 'incident_id'")

    # Deterministic within-incident event order: sys_updated_at, tie-break sys_mod_count,
    # then original file order as a final stable tie-break.
    df["_orig_order"] = np.arange(len(df))
    sort_keys = ["incident_id"]
    if "sys_updated_at" in df.columns:
        sort_keys.append("sys_updated_at")
    if "sys_mod_count" in df.columns:
        sort_keys.append("sys_mod_count")
    sort_keys.append("_orig_order")
    df = df.sort_values(sort_keys, kind="mergesort").reset_index(drop=True)

    # Optional subsample (debug/demo only): keep the earliest N incidents by opened_at.
    max_incidents = ds.get("max_incidents")
    if max_incidents:
        if "opened_at" in df.columns:
            order = df.groupby("incident_id")["opened_at"].min().sort_values()
        else:
            order = pd.Series(range(df["incident_id"].nunique()),
                              index=df["incident_id"].drop_duplicates())
        keep_ids = set(order.index[:int(max_incidents)])
        df = df[df["incident_id"].isin(keep_ids)].reset_index(drop=True)

    # Per-incident event index (0-based) after ordering.
    df["event_idx"] = df.groupby("incident_id").cumcount()

    return RawIncidentEventLog(
        events=df,
        dataset_name=ds.get("name", "unknown"),
        dataset_hash=file_sha256(path),
        column_mapping=mapping,
        n_incidents=int(df["incident_id"].nunique()),
        n_events=int(len(df)),
        meta={"unmapped_columns": missing},
    )
