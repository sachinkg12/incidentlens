"""Build prefix-only states from Abdellatif's published change history."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from incidentlens.evaluation.provenance import digest_file, write_json_atomic


def canonicalize(source):
    df = source.copy(); n_raw = len(df)
    df['_row'] = np.arange(len(df))
    for col in ['issueid', 'field', 'value']:
        df[col] = df[col].astype('string').str.strip().replace('', pd.NA)
    df['field'] = df.field.str.lower()
    df['created'] = pd.to_datetime(df.created, format='mixed', errors='coerce', utc=True).dt.tz_localize(None)
    valid = df.issueid.notna() & df.created.notna() & df.field.isin(['status', 'assignee'])
    df = df.loc[valid].sort_values(['issueid', 'created', '_row'], kind='mergesort').copy()
    df['state'] = df.value.fillna('__unknown_status__').where(df.field.eq('status')).str.lower()
    df['assignee'] = df.value.fillna('__unassigned__').where(df.field.eq('assignee'))
    # No future backfill, final issue snapshot or resolution-time join.
    df[['state', 'assignee']] = df.groupby('issueid', sort=False)[['state', 'assignee']].ffill()
    g = df.groupby('issueid', sort=False)
    out = pd.DataFrame({'number': df.issueid, 'incident_state': df.state,
                        'assignment_group': df.assignee, 'sys_updated_at': df.created,
                        'opened_at': g.created.transform('min'), 'sys_mod_count': g.cumcount()})
    return out.reset_index(drop=True), dict(raw_rows=n_raw, retained_rows=len(out),
                                           dropped_invalid_rows=int((~valid).sum()), cases=int(out.number.nunique()))


def main():
    folder = ROOT / 'data/multi/external_helpdesk'
    output = folder / 'canonical.csv'
    if output.exists():
        raise ValueError('Preserve existing canonical data; choose a versioned adapter/output')
    protocol = ROOT / 'configs/incidentlens_external_helpdesk_20261117.json'
    lock = json.loads(protocol.read_text())
    source = folder / 'issues_change_history.csv'
    expected = lock['source']['file']['content_details']['sha256_hash']
    assert digest_file(source) == expected
    frame, counts = canonicalize(pd.read_csv(source, dtype=str, keep_default_na=False))
    frame.to_csv(output, index=False, date_format='%Y-%m-%d %H:%M:%S.%f')
    write_json_atomic(folder / 'provenance.json', dict(**counts, source=lock['source'],
        raw_sha256=digest_file(source), canonical_sha256=digest_file(output),
        adapter_sha256=digest_file(__file__), protocol_sha256=digest_file(protocol),
        feature_semantics='assignment_group is observed assignee identity, not an organizational team; opened_at is first history observation'))
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    main()
