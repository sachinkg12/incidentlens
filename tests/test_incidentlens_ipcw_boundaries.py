"""Boundary regressions found by the fresh independent audit."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import incidentlens_ipcw_v2 as driver


@pytest.mark.parametrize('scenario,terminal,truth,upper',[
    ('late_support_gap',259200,1,259200),
    ('horizon_support_gap',43200,0,43200),
])
def test_generated_exclusive_support_endpoint_is_not_observable(scenario,terminal,truth,upper):
    p=json.loads(driver.CONFIG.read_text());decision=-864000;horizon=86400
    cases=pd.DataFrame(dict(split=['calibration'],x=[0.],y_true=[truth],p_raw=[.5],
        decision_sec=[decision],deadline_sec=[decision+horizon],terminal_sec=[decision+terminal]),index=['c0'])
    events=pd.DataFrame(dict(incident_id=['c0','c0'],time_sec=[decision-3600,decision+terminal],event_kind=['First','Terminal']))
    frame,_=driver.simulation_frame(cases,events,dict(seed=2026111700),scenario,p)
    assert frame.censor_duration.iloc[0]<upper
    assert not frame.terminal_observed.iloc[0]
    assert driver.terminal_support_fraction(frame.terminal_duration_true,upper,True)==1


def test_inclusive_administrative_endpoint_remains_observable():
    assert driver.terminal_support_fraction([9,10,11],10,False)==pytest.approx(1/3)
    assert driver.terminal_support_fraction([9,10,11],10,True)==pytest.approx(2/3)


def test_v2_does_not_change_scientific_settings():
    old=json.loads((ROOT/'configs/incidentlens_ipcw_20261119.json').read_text())
    new=json.loads(driver.CONFIG.read_text());new.pop('support_diagnostic_endpoints');new['version']=old['version']
    assert new==old


def test_km_and_horizon_boundary_stay_identical():
    import incidentlens_ipcw as old
    args=([1,1,2,3],[True,False,True,False],2)
    a=old.censor_weights(*args);b=driver.censor_weights(*args)
    pd.testing.assert_frame_equal(a[0],b[0])
    for x,y in zip(a[1:5],b[1:5]):np.testing.assert_array_equal(x,y)
    assert a[5:]==b[5:]
