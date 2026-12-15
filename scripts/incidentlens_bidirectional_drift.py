"""Run the original stream experiment with symmetric test-prevalence changes."""
from pathlib import Path
import argparse
import json
import shutil
import incidentlens_controlled_stream as base
from incidentlens.evaluation.provenance import digest_file, write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/incidentlens_bidirectional_drift_20261119.json'


def sources():
    return [CONFIG, ROOT/'scripts/incidentlens_bidirectional_drift.py',
            ROOT/'scripts/verify_incidentlens_bidirectional_drift.py',
            ROOT/'tests/test_incidentlens_bidirectional_drift.py', *[ROOT/'scripts'/f for f in [
                'incidentlens_controlled_stream.py','verify_incidentlens_controlled_stream.py',
                'incidentlens_horizon_v3.py','run_incidentlens_audit.py']],
            ROOT/'src/incidentlens/evaluation/provenance.py']


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();out=args.out.resolve();assert not out.exists()
    p=json.loads(CONFIG.read_text());assert len(list(base.settings(p)))==p['expected_contexts']
    out.mkdir();(out/'streams').mkdir();(out/'frozen_sources').mkdir()
    files=sources()
    for f in files:shutil.copy2(f,out/'frozen_sources'/f.name)
    manifest=dict(protocol=p,sources={str(f.relative_to(ROOT)):digest_file(f) for f in files},
                  runtime=base.h.runtime_signature(),oracle_scope=p['oracle_scope'])
    write_json_atomic(out/'manifest.json',manifest)
    write_json_atomic(out/'STARTED.json',dict(manifest_sha256=digest_file(out/'manifest.json')))
    base.run(out,p)


if __name__=='__main__':main()
