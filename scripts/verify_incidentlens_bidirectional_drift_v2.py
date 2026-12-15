"""Verify frozen drift sources and scope before replaying the original auditor.

The original experiment and its verification report remain unchanged. Numerical
verification runs in a temporary view, and the new report is written separately.
"""
from pathlib import Path
import argparse
import json
import tempfile

import verify_incidentlens_bidirectional_drift as original
from incidentlens.evaluation.provenance import digest_file, write_json_atomic


def check_archive(out):
    """Require the original locked protocol plus matching archived source bytes."""
    out = Path(out).resolve()
    manifest = json.loads((out/'manifest.json').read_text())
    manifest['_actual_manifest_sha256'] = digest_file(out/'manifest.json')
    original.check_protocol(manifest, json.loads((out/'STARTED.json').read_text()))
    if manifest.get('oracle_scope') != manifest['protocol']['oracle_scope']:
        raise ValueError('Manifest oracle_scope contradicts the locked protocol')
    expected = {Path(name).name for name in manifest['sources']}
    if len(expected) != len(manifest['sources']):
        raise ValueError('Archived source names collide')
    frozen = out/'frozen_sources'
    actual = {f.name for f in frozen.iterdir()}
    if actual != expected or any(not f.is_file() for f in frozen.iterdir()):
        raise ValueError('Frozen source inventory differs from the manifest')
    for name, sha in manifest['sources'].items():
        if digest_file(frozen/Path(name).name) != sha:
            raise ValueError(f'Frozen source hash mismatch: {name}')
    return manifest


def verify(out, report_path):
    out, report_path = Path(out).resolve(), Path(report_path).resolve()
    if report_path == out or out in report_path.parents:
        raise ValueError('Write the new verification report outside the original run')
    if report_path.exists():
        raise ValueError('Choose a new verification report path')
    manifest = check_archive(out)
    original_report_sha = digest_file(out/'verification.json')
    # The old auditor writes verification.json. Give it a temporary directory;
    # scientific records are read-only symlink targets, while that report is local.
    with tempfile.TemporaryDirectory(prefix='incidentlens-drift-v2-') as temporary:
        view = Path(temporary)
        for source in out.iterdir():
            if source.name != 'verification.json':
                (view/source.name).symlink_to(source, target_is_directory=source.is_dir())
        original.verify(view)
        report = json.loads((view/'verification.json').read_text())
    # Recheck archive metadata and copies after the potentially long replay.
    checked = check_archive(out)
    if checked != manifest:
        raise ValueError('Archive metadata changed during verification')
    if digest_file(out/'verification.json') != original_report_sha:
        raise ValueError('Original verification report changed during verification')
    report.update(auditor_version='bidirectional-drift-auditor-v2',
                  auditor_v2_sha256=digest_file(Path(__file__)),
                  verified_run=str(out), frozen_source_copies_verified=True,
                  frozen_source_files=len(manifest['sources']),
                  oracle_scope_matches_protocol=True,
                  original_verification_report_unchanged=True,
                  original_verification_sha256=original_report_sha)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(report_path, report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    verify(args.run, args.report)
