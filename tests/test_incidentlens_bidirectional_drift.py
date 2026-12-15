import json
from pathlib import Path
import sys
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import incidentlens_controlled_stream as base
import verify_incidentlens_bidirectional_drift as verifier


def test_new_grid_changes_only_test_prevalence():
    p=json.loads((ROOT/'configs/incidentlens_bidirectional_drift_20261119.json').read_text())
    assert len(list(base.settings(p)))==480
    assert p['test_logit_shift']['prevalence_increase']==-p['test_logit_shift']['prevalence_drop']==1.5
    spec=dict(delay_days=14,wait_hours=48,drop=.75,seed=p['seeds'][0])
    frames=[base.generate(p,dict(regime=r,**spec)) for r in p['regimes']]
    for f in frames[1:]:
        assert frames[0].loc[frames[0].split.eq('calibration')].equals(f.loc[f.split.eq('calibration')])
        np.testing.assert_array_equal(frames[0].p_raw,f.p_raw)
    test=frames[0].split.eq('test')
    assert np.all(frames[1].loc[test,'p_true']<frames[0].loc[test,'p_true'])
    assert np.all(frames[2].loc[test,'p_true']>frames[0].loc[test,'p_true'])


def test_embedded_protocol_tampering_rejected():
    with pytest.raises(AssertionError):verifier.check_protocol({'protocol':{}},{})
