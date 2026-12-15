"""Reject changed results and stale verification records."""
from pathlib import Path
import json
from incidentlens.evaluation.provenance import digest_file
ROOT=Path(__file__).resolve().parents[1]

def bind_verified_run(folder,inputs):
    report=json.loads((folder/'verification.json').read_text())
    assert report['all_checks_passed']
    assert report['manifest_sha256']==digest_file(folder/'manifest.json')
    assert report['result_hashes_sha256']==digest_file(folder/'result_hashes.json')
    if report.get('auditor_file'):
        assert digest_file(ROOT/report['auditor_file'])==report['auditor_sha256']
    for rel,sha in json.loads((folder/'result_hashes.json').read_text()).items():
        f=folder/rel;assert digest_file(f)==sha,rel
        inputs[str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f)]=sha
    for name in ['manifest.json','result_hashes.json','verification.json','COMPLETE.json']:
        f=folder/name;inputs[str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f)]=digest_file(f)
