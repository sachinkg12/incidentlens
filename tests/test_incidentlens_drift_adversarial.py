"""Fast archive-integrity regressions without repeating the numerical grid."""
from pathlib import Path
import json
import shutil
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import verify_incidentlens_bidirectional_drift_v2 as auditor

RUN = ROOT/'outputs/incidentlens_bidirectional_drift_20261119_v1'


@pytest.fixture
def archive(tmp_path):
    # Build a fresh source-lock fixture; no historical archive is required.
    protocol = json.loads(auditor.original.CONFIG.read_text())
    names = ['scripts/incidentlens_controlled_stream.py',
             'scripts/incidentlens_bidirectional_drift.py',
             'scripts/verify_incidentlens_bidirectional_drift.py',
             'scripts/verify_incidentlens_controlled_stream.py',
             'tests/test_incidentlens_bidirectional_drift.py',
             'scripts/incidentlens_horizon_v3.py',
             'scripts/run_incidentlens_audit.py',
             'src/incidentlens/evaluation/provenance.py',
             str(auditor.original.CONFIG.relative_to(ROOT))]
    manifest = dict(protocol=protocol, oracle_scope=protocol['oracle_scope'],
                    sources={n:auditor.digest_file(ROOT/n) for n in names},
                    runtime=auditor.original.runtime_signature())
    auditor.write_json_atomic(tmp_path/'manifest.json', manifest)
    auditor.write_json_atomic(tmp_path/'STARTED.json',
                              dict(manifest_sha256=auditor.digest_file(tmp_path/'manifest.json')))
    (tmp_path/'frozen_sources').mkdir()
    for name in names:
        shutil.copyfile(ROOT/name, tmp_path/'frozen_sources'/Path(name).name)
    auditor.check_archive(tmp_path)
    return tmp_path


def test_original_archive_inventory_and_scope(archive):
    manifest = auditor.check_archive(archive)
    assert manifest['oracle_scope'] == manifest['protocol']['oracle_scope']


def test_corrupted_frozen_source_rejected(archive):
    (archive/'frozen_sources/incidentlens_controlled_stream.py').write_text('raise RuntimeError("changed")\n')
    with pytest.raises(ValueError, match='Frozen source hash mismatch'):
        auditor.check_archive(archive)


@pytest.mark.parametrize('mutation', ['missing', 'unexpected'])
def test_frozen_inventory_change_rejected(archive, mutation):
    if mutation == 'missing':
        (archive/'frozen_sources/incidentlens_controlled_stream.py').unlink()
    else:
        (archive/'frozen_sources/unlisted.py').write_text('pass\n')
    with pytest.raises(ValueError, match='Frozen source inventory'):
        auditor.check_archive(archive)


def test_contradictory_scope_rejected_even_with_rehashed_started(archive):
    path = archive/'manifest.json'
    manifest = json.loads(path.read_text())
    manifest['oracle_scope'] = 'Contradicts the locked protocol.'
    auditor.write_json_atomic(path, manifest)
    auditor.write_json_atomic(archive/'STARTED.json',
                              dict(manifest_sha256=auditor.digest_file(path)))
    with pytest.raises(ValueError, match='oracle_scope contradicts'):
        auditor.check_archive(archive)
