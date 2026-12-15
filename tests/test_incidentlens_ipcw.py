import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import incidentlens_ipcw as driver


def test_hand_computed_reverse_km_ties_and_horizon_boundary():
    km,ty,hy,tw,hw,status,gh=driver.censor_weights([1,1,2,3],[True,False,True,False],2)
    np.testing.assert_allclose(km.g_after,[2/3,2/3,0])
    np.testing.assert_allclose(driver.g_left(km,[0,1,2,3,4]),[1,1,2/3,2/3,0])
    np.testing.assert_array_equal(ty,[0,-1,0,-1])
    np.testing.assert_array_equal(hy,[0,-1,0,1])
    np.testing.assert_allclose(tw,[1,0,1.5,0]);np.testing.assert_allclose(hw,[1,0,1.5,1.5])
    assert status=='ok' and gh==pytest.approx(2/3) and hw.sum()==pytest.approx(4)


def test_no_censoring_is_identity():
    km,_,_,tw,hw,status,gh=driver.censor_weights([1,3,4],[True]*3,2)
    assert status=='ok' and gh==1
    np.testing.assert_array_equal(tw,np.ones(3));np.testing.assert_array_equal(hw,np.ones(3))


def test_horizon_support_failure_explicit():
    _,_,_,_,hw,status,gh=driver.censor_weights([1,2,3],[False]*3,4)
    assert status=='censoring_horizon_no_support' and gh==0
    assert np.all(hw==0)


def test_integer_sample_weights_match_expansion():
    raw=np.linspace(.05,.95,40);y=(raw>.4).astype(int);w=np.resize([1,2,3],40)
    x=np.linspace(.1,.9,17)
    a,ma=driver.fit_weighted(y,raw,w,x)
    b,mb=driver.fit_weighted(np.repeat(y,w),np.repeat(raw,w),np.ones(w.sum()),x)
    assert ma['status']==mb['status']=='ok'
    np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)


def test_zero_weight_class_does_not_supply_support():
    p,m=driver.fit_weighted(np.r_[np.zeros(30),1],np.linspace(.1,.9,31),np.r_[np.ones(30),0],np.array([.5]))
    assert p is None and m['status']=='insufficient_calibration_support'


def test_empty_reference_retained_without_prediction_call():
    f=pd.DataFrame({k:pd.Series(dtype=float) for k in ['p_raw','time_observed','followup_y']})
    f['terminal_observed']=pd.Series(dtype=bool)
    _,km,maps,pred,diag=driver.fit_variants(f,np.array([.2,.8]),24,False)
    assert len(km)==0 and pred=={} and diag['n_eligible']==0
    assert maps['horizon_ipcw']['status']=='insufficient_censoring_sample'
    assert maps['terminal']['status']=='insufficient_calibration_support'


def test_hidden_truth_is_not_an_estimator_input():
    n=80;raw=np.linspace(.1,.9,n);y=(raw>.4).astype(int)
    f=pd.DataFrame(dict(p_raw=raw,y_true=y,time_observed=np.where(y,3,1),
                        terminal_observed=np.ones(n,bool),followup_y=y))
    _,_,maps,a,_=driver.fit_variants(f,raw,2,True)
    f.y_true=1-f.y_true
    _,_,other,b,_=driver.fit_variants(f,raw,2,True)
    for name in ['terminal','followup','coverage_unweighted','terminal_ipcw','terminal_ipcw_normalized','horizon_ipcw']:
        np.testing.assert_array_equal(a[name],b[name]);assert maps[name]==other[name]


def test_invalid_weights_rejected():
    with pytest.raises(ValueError):driver.fit_weighted([0,1],[.1,.9],[1,-1],[.5])


def test_administrative_cutoff_rejects_terminal_at_exact_cutoff():
    f=pd.DataFrame(dict(raw=[.5,.6],y=[1,1],decision_at=['2020-01-01','2020-01-01'],
                        deadline_at=['2020-01-02','2020-01-02'],label_available_at=['2020-01-02']*2,
                        first_terminal_at=['2020-01-03','2020-01-02']))
    frame,h=driver.real_frame(f,'2020-01-03',24)
    assert frame.terminal_observed.tolist()==[False,True]
    assert frame.time_observed.iloc[0]==48*3600*10**9-1
