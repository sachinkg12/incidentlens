"""Complete isotonic-map checks reject corruption outside test-score coverage."""
import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('calibrator_auditor_v3',Path(__file__).resolve().parents[1]/'scripts/verify_incidentlens_calibrator_pooling_v3.py')
v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)


def test_rehashed_unused_knot_rejected_after_valid_fixture_passes(tmp_path):
    y=np.concatenate([np.r_[np.ones(n),np.zeros(100-n)] for n in [20,40,60,80]])
    p=np.repeat([.1,.3,.7,.9],100);x,z=v.canonical_knots(y,p)
    model={'x_knots':x.tolist(),'y_knots':z.tolist()};v.check_isotonic_map(model,y,p)
    before=np.interp([.5],x,z)
    model['y_knots'][0]+=.01
    path=tmp_path/'map.json';path.write_text(json.dumps(model))
    lock=tmp_path/'result_hashes.json';lock.write_text(json.dumps({path.name:v.core.digest(path)}))
    assert json.loads(lock.read_text())[path.name]==v.core.digest(path)
    assert np.array_equal(before,np.interp([.5],model['x_knots'],model['y_knots']))
    with pytest.raises(AssertionError):v.check_isotonic_map(json.loads(path.read_text()),y,p)


def test_duplicate_weights_and_redundant_plateau_knots_are_checked():
    y=np.array([1,1,1,0]);p=np.array([.1,.1,.1,.9])
    model={'x_knots':[.1,.9],'y_knots':[.75,.75]}
    v.check_isotonic_map(model,y,p)
    model['y_knots'][0]=.5
    with pytest.raises(AssertionError):v.check_isotonic_map(model,y,p)
    y=np.array([0,1,0,1,0,1]);p=np.repeat([.1,.5,.9],2)
    v.check_isotonic_map({'x_knots':[.1,.5,.9],'y_knots':[.5,.5+1e-16,.5+1e-16]},y,p)
