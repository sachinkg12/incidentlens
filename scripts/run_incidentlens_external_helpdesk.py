"""Apply the unchanged horizon procedure to a locked independent source."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
import pandas as pd
import yaml
import incidentlens_horizon as h
from incidentlens.evaluation.provenance import digest_file, ensure_manifest, write_json_atomic


def main():
    out = ROOT / 'outputs/incidentlens_external_helpdesk_20261117'
    lockpath = ROOT / 'configs/incidentlens_external_helpdesk_20261117.json'
    lock = json.loads(lockpath.read_text())
    cfg = yaml.safe_load((ROOT / 'configs/dataset_external_helpdesk.yaml').read_text())
    protocol = json.loads(h.PROTOCOL.read_text())
    protocol['terminal_states']['external_helpdesk'] = lock['terminal_states']
    protocol['external_check'] = lock
    sources = [Path(__file__).resolve(), ROOT / 'scripts/incidentlens_horizon.py',
               ROOT / 'scripts/adapt_external_helpdesk.py', lockpath,
               ROOT / 'configs/dataset_external_helpdesk.yaml', h.PROTOCOL]
    manifest = dict(protocol=protocol, configs={'external_helpdesk': cfg},
        runtime=h.runtime_signature(), datasets=['external_helpdesk'],
        horizon_sources={str(p.relative_to(ROOT)): digest_file(p) for p in sources},
        data_hashes={'external_helpdesk': digest_file(ROOT / cfg['dataset']['path'])})
    ensure_manifest(out, manifest)
    if (out / 'STARTED.json').exists():
        raise ValueError('Started runs are immutable')
    (out / 'predictions').mkdir()
    write_json_atomic(out / 'STARTED.json', {'manifest_sha256': digest_file(out / 'manifest.json')})
    rows, cohorts, reviews = h.run_log(out, 'external_helpdesk', cfg, protocol)
    for name, data in [('metrics', rows), ('cohorts', cohorts), ('reviews', reviews)]:
        pd.DataFrame(data).to_csv(out / f'{name}.csv', index=False)
    write_json_atomic(out / 'COMPLETE.json', dict(classifiers=sum(r['variant'] == 'raw' and r['status'] == 'ok' for r in rows),
                                                 metric_rows=len(rows), review_rows=len(reviews)))


if __name__ == '__main__':
    main()
