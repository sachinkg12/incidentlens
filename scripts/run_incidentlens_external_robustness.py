"""Apply the fixed RF/SVM sensitivity to the separate helpdesk cohorts."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
import incidentlens_robustness as r
import incidentlens_horizon as h
from incidentlens.evaluation.provenance import digest_file, ensure_manifest, write_json_atomic


def main():
    path = ROOT / 'configs/incidentlens_external_robustness_20261117.json'
    protocol = json.loads(path.read_text())
    base = ROOT / protocol['base_run']
    for name, sha in protocol['base_file_hashes'].items():
        assert digest_file(base / name) == sha, name
    bm = json.loads((base / 'manifest.json').read_text())
    for group in [bm['horizon_sources'], bm['runtime']['source_hashes']]:
        for name, sha in group.items():
            assert digest_file(ROOT / name) == sha, name
    out = ROOT / 'outputs/incidentlens_external_robustness_20261117'
    manifest = dict(protocol=protocol, protocol_sha256=digest_file(path), protocol_path=str(path.relative_to(ROOT)),
                    runtime=h.runtime_signature(), driver_sha256=digest_file(ROOT / 'scripts/incidentlens_robustness.py'),
                    wrapper_path=str(Path(__file__).resolve().relative_to(ROOT)), wrapper_sha256=digest_file(__file__),
                    paired_analysis_sha256=digest_file(ROOT / 'scripts/analyze_incidentlens_horizon.py'),
                    test_sha256=digest_file(ROOT / 'tests/test_incidentlens_robustness.py'))
    ensure_manifest(out, manifest)
    if (out / 'STARTED.json').exists():
        raise ValueError('Preserve started runs')
    (out / 'predictions').mkdir()
    write_json_atomic(out / 'STARTED.json', {'manifest_sha256': digest_file(out / 'manifest.json')})
    r.run(out, protocol, bm)


if __name__ == '__main__':
    main()
