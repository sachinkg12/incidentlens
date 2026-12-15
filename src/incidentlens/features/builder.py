"""Build leakage-safe features from the first k events of each incident.

Two pieces:
  - build_snapshot_features(raw, k, config): raw per-incident feature frame (index=incident_id),
    using ONLY events with event_idx < k. Static fields carry a `_0` suffix (first event);
    lifecycle aggregates describe the first-k window.
  - FeatureEncoder: fit on TRAIN rows only, transform any rows -> dense numeric matrix.
    High-cardinality cats -> frequency encoding; low-card cats -> rare-collapsed one-hot;
    numerics -> median impute (+ missing indicator). Trees consume raw; scaling lives in the
    logistic model wrapper.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data.loader import RawIncidentEventLog
from .leakage import OUTCOME_FEATURES

STATIC_CATEGORICAL = [
    "category", "subcategory", "impact", "urgency", "priority",
    "assignment_group", "contact_type", "location", "opened_by",
    "caller_id", "cmdb_ci", "u_symptom", "knowledge", "notify", "incident_state",
]
CHANGE_TRACKED = ["priority", "impact", "urgency", "category", "subcategory", "incident_state"]


def build_snapshot_features(raw: RawIncidentEventLog, k: int, config: dict) -> pd.DataFrame:
    ev = raw.events
    assert not OUTCOME_FEATURES.intersection(_windowed_columns_used()), "builder must not read outcome cols"
    win = ev[ev["event_idx"] < k].copy()
    g = win.groupby("incident_id", sort=False)

    first = win[win["event_idx"] == 0].set_index("incident_id")
    out = pd.DataFrame(index=first.index)

    # --- Static features from the first event (suffix _0) ---
    for col in STATIC_CATEGORICAL:
        if col in first.columns:
            out[f"{col}_0"] = first[col].astype("string")

    if "opened_at" in first.columns:
        oa = first["opened_at"]
        out["open_hour"] = oa.dt.hour
        out["open_dayofweek"] = oa.dt.dayofweek
        out["open_month"] = oa.dt.month
        out["open_is_weekend"] = (oa.dt.dayofweek >= 5).astype("float")

    # --- Early lifecycle aggregates over the first-k window ---
    out["n_events_observed"] = g.size()

    if "sys_updated_at" in win.columns and "opened_at" in win.columns:
        last_update = g["sys_updated_at"].max()
        open_time = g["opened_at"].min()
        out["elapsed_hours"] = (last_update - open_time).dt.total_seconds() / 3600.0

    if "assignment_group" in win.columns:
        out["n_unique_assignment_groups"] = g["assignment_group"].nunique()
        out["n_assignment_group_changes"] = g["assignment_group"].apply(_n_changes)
        out["latest_assignment_group"] = g["assignment_group"].last().astype("string")

    if "incident_state" in win.columns:
        out["n_state_changes"] = g["incident_state"].apply(_n_changes)
        out["latest_state"] = g["incident_state"].last().astype("string")

    if "sys_updated_by" in win.columns:
        out["n_unique_updaters"] = g["sys_updated_by"].nunique()

    for col in CHANGE_TRACKED:
        if col in win.columns:
            out[f"{col}_changed"] = g[col].apply(lambda s: float(s.nunique(dropna=True) > 1))

    # Accumulating counters AT the window boundary (value at event k-1). Safe-at-window-k.
    if "reassignment_count" in win.columns:
        out["reassignment_count_at_k"] = g["reassignment_count"].last()
    if "reopen_count" in win.columns:
        out["reopen_count_at_k"] = g["reopen_count"].last()
    if "sys_mod_count" in win.columns:
        out["sys_mod_count_at_k"] = g["sys_mod_count"].last()

    return out


def _n_changes(s: pd.Series) -> float:
    """Count changes only between adjacent, known observations.

    Unknowns do not establish a change and break continuity: A, unknown, B
    does not prove a directly observed A-to-B transition. Missingness remains
    available through the encoder rather than masquerading as a handoff.
    """
    vals = s.tolist()
    return float(sum(1 for a, b in zip(vals, vals[1:])
                     if pd.notna(a) and pd.notna(b) and a != b))


def _windowed_columns_used() -> set[str]:
    used = set(STATIC_CATEGORICAL) | {
        "opened_at", "sys_updated_at", "sys_updated_by",
        "reassignment_count", "reopen_count", "sys_mod_count",
    }
    return used


# --------------------------------------------------------------------------- #
# Encoder
# --------------------------------------------------------------------------- #
@dataclass
class FeatureEncoder:
    high_card_cols: list[str]
    rare_min_count: int
    freq_maps: dict = field(default_factory=dict)         # high-card col -> {level: freq}
    onehot_levels: dict = field(default_factory=dict)     # low-card col -> [levels incl __other__]
    numeric_cols: list[str] = field(default_factory=list)
    numeric_median: dict = field(default_factory=dict)
    numeric_has_na: dict = field(default_factory=dict)
    feature_names_: list[str] = field(default_factory=list)

    RARE = "__other__"

    def _split_columns(self, df: pd.DataFrame) -> tuple[list[str], list[str]]:
        cat = [c for c in df.columns if str(df[c].dtype) in ("string", "object")]
        num = [c for c in df.columns if c not in cat]
        return cat, num

    def fit(self, df: pd.DataFrame) -> "FeatureEncoder":
        cat_cols, num_cols = self._split_columns(df)
        self.numeric_cols = num_cols
        for c in num_cols:
            self.numeric_median[c] = float(np.nanmedian(pd.to_numeric(df[c], errors="coerce")))
            self.numeric_has_na[c] = bool(df[c].isna().any())

        for c in cat_cols:
            s = df[c].fillna("__nan__").astype(str)
            counts = s.value_counts()
            if c in self.high_card_cols:
                self.freq_maps[c] = counts.to_dict()
            else:
                kept = counts[counts >= self.rare_min_count].index.tolist()
                self.onehot_levels[c] = sorted(kept) + [self.RARE]
        self._build_names()
        return self

    def _build_names(self) -> None:
        names: list[str] = []
        for c in self.numeric_cols:
            names.append(c)
            if self.numeric_has_na.get(c):
                names.append(f"{c}__isna")
        for c in self.high_card_cols:
            if c in self.freq_maps:
                names.append(f"{c}__freq")
        for c, levels in self.onehot_levels.items():
            names.extend(f"{c}={lv}" for lv in levels)
        self.feature_names_ = names

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        cols: list[np.ndarray] = []
        n = len(df)
        for c in self.numeric_cols:
            raw = pd.to_numeric(df.get(c, pd.Series(index=df.index)), errors="coerce")
            filled = raw.fillna(self.numeric_median.get(c, 0.0)).to_numpy(dtype=float)
            cols.append(filled)
            if self.numeric_has_na.get(c):
                cols.append(raw.isna().to_numpy(dtype=float))
        for c in self.high_card_cols:
            if c in self.freq_maps:
                s = df.get(c, pd.Series(index=df.index)).fillna("__nan__").astype(str)
                cols.append(s.map(self.freq_maps[c]).fillna(0.0).to_numpy(dtype=float))
        for c, levels in self.onehot_levels.items():
            s = df.get(c, pd.Series(index=df.index)).fillna("__nan__").astype(str)
            level_set = set(levels)
            s = s.where(s.isin(level_set), self.RARE)
            for lv in levels:
                cols.append((s == lv).to_numpy(dtype=float))
        X = np.column_stack(cols) if cols else np.empty((n, 0))
        return X, self.feature_names_


def make_encoder(config: dict) -> FeatureEncoder:
    fc = config["features"]
    return FeatureEncoder(
        high_card_cols=[f"{c}_0" for c in fc["high_cardinality_columns"]] + ["latest_assignment_group"],
        rare_min_count=fc["rare_level_min_count"],
    )
