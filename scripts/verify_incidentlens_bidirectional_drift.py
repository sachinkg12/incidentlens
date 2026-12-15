"""Independent old auditor replays new drift grid; check common-history identity."""
from pathlib import Path
import argparse
import json
import itertools
import pandas as pd
import numpy as np
import verify_incidentlens_controlled_stream as auditor
from incidentlens.evaluation.provenance import digest_file, write_json_atomic
from run_incidentlens_audit import runtime_signature

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/incidentlens_bidirectional_drift_20261119.json'


def check_protocol(manifest,started):
    assert manifest['protocol']==json.loads(CONFIG.read_text())
    expected={'configs/incidentlens_bidirectional_drift_20261119.json',
              'scripts/incidentlens_bidirectional_drift.py','scripts/verify_incidentlens_bidirectional_drift.py',
              'tests/test_incidentlens_bidirectional_drift.py','scripts/incidentlens_controlled_stream.py',
              'scripts/verify_incidentlens_controlled_stream.py','scripts/incidentlens_horizon_v3.py',
              'scripts/run_incidentlens_audit.py','src/incidentlens/evaluation/provenance.py'}
    assert set(manifest['sources'])==expected
    for f,h in manifest['sources'].items():assert digest_file(ROOT/f)==h,f
    assert manifest['runtime']==runtime_signature()
    assert started['manifest_sha256']==manifest['_actual_manifest_sha256']


def verify(out):
    auditor.check_protocol=check_protocol
    auditor.verify(out)
    p=json.loads(CONFIG.read_text());old=ROOT/'outputs/incidentlens_controlled_stream_20261117_v3'
    hashes=json.loads((old/'result_hashes.json').read_text());baseline=0
    read=lambda f:pd.read_csv(f,float_precision='round_trip')
    for delay,wait,drop,seed in itertools.product(p['positive_delay_days'],p['followup_mean_hours'],p['nonterminal_drop'],p['seeds']):
        stem=f'd{delay}_w{wait}_m{int(drop*100)}_s{seed}'
        cases=[read(out/'streams'/f'{regime}_{stem}.cases.csv.gz') for regime in p['regimes']]
        # Future prevalence changes must not change any calibration record or score.
        for c in cases[1:]:
            pd.testing.assert_frame_equal(c[c.split.eq('calibration')].reset_index(drop=True),cases[0][cases[0].split.eq('calibration')].reset_index(drop=True))
            assert np.array_equal(c.p_raw,cases[0].p_raw)
            assert np.array_equal(c.x,cases[0].x)
        for regime in ['stationary_delays','prevalence_drop']:
            key=f'{regime}_{stem}'
            for suffix in ['cases.csv.gz','events.csv.gz','predictions.csv.gz']:
                rel=f'streams/{key}.{suffix}';assert digest_file(old/rel)==hashes[rel]
                pd.testing.assert_frame_equal(read(old/rel),read(out/rel),check_exact=True)
            baseline+=1
    report=json.loads((out/'verification.json').read_text())
    report.update(baseline_contexts_identical=baseline,paired_calibration_histories_identical=True,
                  wrapper_auditor_sha256=digest_file(__file__),manifest_sha256=digest_file(out/'manifest.json'))
    write_json_atomic(out/'verification.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['scope']},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);verify(p.parse_args().run.resolve())
