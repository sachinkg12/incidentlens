"""Leakage guard — the single most important correctness gate.

OUTCOME_FEATURES must never appear as model inputs. Accumulating fields are only
allowed as their windowed @k snapshot value, never their terminal value.
"""
from __future__ import annotations

# Raw columns that are outcomes or only known at/after closure. Never features.
OUTCOME_FEATURES = frozenset(
    {
        "resolved_at",
        "closed_at",
        "made_sla",
        "closed_code",
        "resolved_by",
    }
)

# Features that are running observations of a monotone quantity a label is derived from.
# Including them isn't "early signal" — at large k they reconstruct the label (circular
# observation, not prediction). NOTE: this excludes the running COUNT/volume accumulators only;
# qualitative current-state features (latest_state, latest_assignment_group) and change flags
# (priority_changed, ...) are legitimate decision-time signals and are KEPT.
#
# Generic activity/volume accumulators — monotone in k, they proxy every difficulty component
# (they are the same class as sys_mod_count). Excluded for EVERY target, for consistency.
_ACTIVITY_ACCUM = (
    "sys_mod_count_at_k",
    "n_state_changes",
    "n_unique_updaters",
    "n_events_observed",  # < k also reveals an incident that already terminated early
)
# Direct reconstructions of the reassignment count (the high_reassignment label quantity).
_REASSIGNMENT_RECON = ("reassignment_count_at_k", "n_assignment_group_changes", "n_unique_assignment_groups")
_REOPEN_RECON = ("reopen_count_at_k",)
_PRIORITY_CIRCULAR = ("impact_0", "urgency_0", "priority_0")  # Fork 2

# elapsed_hours is a partial measurement of total resolution time. Circular for the
# resolution-derived labels under the STRICT regime; kept under the OPERATIONAL regime.
ELAPSED_RESOLUTION = ("elapsed_hours",)
ELAPSED_EXCLUDED_TARGETS = frozenset({"long_resolution", "difficult_incident"})

# Target -> feature base names to drop for that target (every target also drops _ACTIVITY_ACCUM).
TARGET_FEATURE_EXCLUSIONS = {
    "high_priority": _ACTIVITY_ACCUM + _PRIORITY_CIRCULAR,
    "high_reassignment": _ACTIVITY_ACCUM + _REASSIGNMENT_RECON,
    "reopened": _ACTIVITY_ACCUM + _REOPEN_RECON,
    "long_resolution": _ACTIVITY_ACCUM,
    # difficult_incident = OR of all components -> inherits the UNION of their exclusions.
    # Includes impact_0/urgency_0 because priority (hence the high_priority component) is
    # deterministically reconstructable from them.
    "difficult_incident": (
        _ACTIVITY_ACCUM + _REASSIGNMENT_RECON + _REOPEN_RECON + _PRIORITY_CIRCULAR
    ),
}


def assert_no_outcome_features(feature_names) -> None:
    bad = OUTCOME_FEATURES.intersection(feature_names)
    if bad:
        raise AssertionError(f"Outcome/leakage columns present in features: {sorted(bad)}")


def excluded_features_for(target: str, exclude_elapsed: bool = False) -> tuple[str, ...]:
    base = TARGET_FEATURE_EXCLUSIONS.get(target, ())
    if exclude_elapsed and target in ELAPSED_EXCLUDED_TARGETS:
        base = base + ELAPSED_RESOLUTION
    return base
