"""Check source adapter against retrospective enrichment and future backfill."""
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from adapt_external_helpdesk import canonicalize


def history():
    return pd.DataFrame({'issueid': ['A'] * 4,
        'field': ['assignee', 'status', 'assignee', 'status'],
        'value': ['U1', 'In Progress', 'U2', 'Resolved'],
        'created': ['2020-01-01 00:00+00:00', '2020-01-01 00:30+00:00',
                    '2020-01-01 10:00+00:00', '2020-01-02 00:00+00:00']})


def test_no_state_backfill_from_future_status():
    result, _ = canonicalize(history())
    assert pd.isna(result.incident_state.iloc[0])
    assert result.incident_state.tolist()[1:] == ['in progress', 'in progress', 'resolved']
    assert result.assignment_group.tolist() == ['U1', 'U1', 'U2', 'U2']


def test_future_truncation_preserves_prefix_exactly():
    full, _ = canonicalize(history()); truncated, _ = canonicalize(history().iloc[:2])
    pd.testing.assert_frame_equal(full.iloc[:2].reset_index(drop=True), truncated)


def test_final_snapshot_columns_have_no_effect():
    raw = history(); baseline, _ = canonicalize(raw)
    raw['issue_resolution_date'] = '1900-01-01'; raw['last_assignee'] = 'SECRET'
    attacked, _ = canonicalize(raw)
    pd.testing.assert_frame_equal(baseline, attacked)


def test_invalid_rows_not_imputed_as_events():
    raw = history(); raw.loc[1, 'created'] = 'bad'; raw.loc[2, 'field'] = 'comments'
    result, counts = canonicalize(raw)
    assert len(result) == 2 and counts['dropped_invalid_rows'] == 2


def test_explicit_unassignment_does_not_keep_previous_person():
    raw = history(); raw.loc[2, 'value'] = ''
    result, _ = canonicalize(raw)
    assert result.assignment_group.tolist() == ['U1', 'U1', '__unassigned__', '__unassigned__']


def test_explicit_unknown_status_does_not_keep_previous_state():
    raw = history(); raw.loc[3, 'value'] = ''
    result, _ = canonicalize(raw)
    assert result.incident_state.iloc[-1] == '__unknown_status__'
