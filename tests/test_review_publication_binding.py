"""Publication assets must reject stale verification and changed results."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import pytest
from verified_results import bind_verified_run
from incidentlens_calibration_controls import digest


def verified(tmp_path):
    (tmp_path/'manifest.json').write_text('{}')
    (tmp_path/'COMPLETE.json').write_text('{}')
    (tmp_path/'summary.csv').write_text('n\n30\n')
    (tmp_path/'result_hashes.json').write_text(json.dumps({'summary.csv':digest(tmp_path/'summary.csv')}))
    report=dict(all_checks_passed=True,manifest_sha256=digest(tmp_path/'manifest.json'),result_hashes_sha256=digest(tmp_path/'result_hashes.json'))
    (tmp_path/'verification.json').write_text(json.dumps(report))


@pytest.mark.parametrize('attack',['result','manifest','verification'])
def test_exporter_rejects_stale_or_changed_verified_evidence(tmp_path,attack):
    verified(tmp_path);inputs={};bind_verified_run(tmp_path,inputs)
    assert str(tmp_path/'summary.csv') in inputs
    if attack=='result':(tmp_path/'summary.csv').write_text('n\n31\n')
    elif attack=='manifest':(tmp_path/'manifest.json').write_text('{"changed":true}')
    else:
        r=json.loads((tmp_path/'verification.json').read_text());r['all_checks_passed']=False;(tmp_path/'verification.json').write_text(json.dumps(r))
    with pytest.raises(AssertionError):bind_verified_run(tmp_path,{})
