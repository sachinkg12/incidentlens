"""Adversarial invariants for the exploratory extension, before real-data fits."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip('catboost', reason='Install requirements-optional.txt for the optional classifier extension')

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import incidentlens_extension as ext
from incidentlens.data.loader import RawIncidentEventLog
from incidentlens.labels.difficulty import build_incident_facts


@pytest.fixture
def cfg():
    return yaml.safe_load((ext.ROOT/'configs/experiment_default.yaml').read_text())


@pytest.fixture
def raw():
    start=pd.Timestamp('2020-01-01')
    ev=pd.DataFrame(dict(incident_id=['A']*5+['B']*2,event_idx=[0,1,2,3,4,0,1],
        sys_updated_at=[start+pd.Timedelta(hours=h) for h in [0,1,2,4,9,0,10]],
        opened_at=[start]*7,sys_created_at=[start]*7,
        resolved_at=[start+pd.Timedelta(hours=12)]*7,
        incident_state=['New','Active','Active','Active','Resolved','New','Resolved'],
        assignment_group=['G','G',None,'H','H','G','G'],priority=['3 - Moderate']*7,
        reassignment_count=[0,0,0,1,1,0,0],reopen_count=[0]*7,sys_mod_count=range(7)))
    return RawIncidentEventLog(ev,'toy','toy',{},2,7)


def test_clock_does_not_read_future_records(raw,cfg):
    facts=build_incident_facts(raw)
    b,r,s=ext.scheduled_snapshot(raw,facts,cfg,'uci',4)
    attacked=raw.events.copy()
    mask=attacked.sys_updated_at.gt(pd.Timestamp('2020-01-01 04:00'))
    attacked.loc[mask,'assignment_group']='FUTURE_SECRET'
    attacked.loc[mask,'priority']='1 - Critical'
    attacked.loc[mask,'reassignment_count']=9999
    attacked.loc[mask,'sys_mod_count']=999999
    _,r2,_=ext.scheduled_snapshot(ext.replace(raw,events=attacked),facts,cfg,'uci',4)
    pd.testing.assert_frame_equal(r,r2)
    assert r.loc['A','last_gap_hours']==2
    assert r.loc['B','last_update_age_hours']==4


def test_outcome_perturbations_change_eligibility_not_features(raw,cfg):
    facts=build_incident_facts(raw)
    _,r,s=ext.scheduled_snapshot(raw,facts,cfg,'uci',4)
    attacked=raw.events.copy();attacked['resolved_at']=pd.Timestamp('2019-01-01')
    attacked['made_sla']='SECRET';attacked['closed_code']='SECRET';attacked['resolved_by']='SECRET'
    afacts=build_incident_facts(ext.replace(raw,events=attacked))
    _,r2,s2=ext.scheduled_snapshot(ext.replace(raw,events=attacked),afacts,cfg,'uci',4)
    pd.testing.assert_frame_equal(r,r2)
    assert s.open_supported.all() and not s2.open_supported.any()


def test_resolution_tie_missing_and_late_creation_excluded(raw,cfg):
    facts=build_incident_facts(raw)
    facts.loc['A','resolved_at']=pd.Timestamp('2020-01-01 04:00')
    facts.loc['B','resolved_at']=pd.NaT
    _,_,status=ext.scheduled_snapshot(raw,facts,cfg,'uci',4)
    assert not status.open_supported.any()
    facts=build_incident_facts(raw)
    attacked=raw.events.copy();attacked['sys_created_at']=pd.Timestamp('2020-01-02')
    _,_,status=ext.scheduled_snapshot(ext.replace(raw,events=attacked),facts,cfg,'uci',4)
    assert not status.open_supported.any()


def test_missing_group_breaks_dwell_continuity(raw,cfg):
    facts=build_incident_facts(raw)
    _,r,_=ext.scheduled_snapshot(raw,facts,cfg,'uci',4)
    assert r.loc['A','time_in_current_group_hours']==0
    assert r.loc['A','time_in_current_state_hours']==3
    ev=raw.events.copy();ev.loc[3,'assignment_group']=None
    _,r,_=ext.scheduled_snapshot(ext.replace(raw,events=ev),facts,cfg,'uci',4)
    assert pd.isna(r.loc['A','time_in_current_group_hours'])


def test_event5_timing_cannot_read_sixth_tied_event(raw,cfg):
    ev=raw.events[raw.events.incident_id.eq('A')].copy()
    ev.loc[ev.index[-1],'incident_state']='Active'
    later=ev.iloc[-1:].copy();later['event_idx']=5;later['assignment_group']='SECRET'
    one=ext.replace(raw,events=ev)
    two=ext.replace(raw,events=pd.concat([ev,later]))
    facts=build_incident_facts(one)
    _,r1,_=ext.event_five(one,facts,cfg,'uci');_,r2,_=ext.event_five(two,facts,cfg,'uci')
    pd.testing.assert_frame_equal(r1,r2)


def test_encoder_and_native_categories_do_not_learn_test_values(cfg):
    frame=pd.DataFrame({'group_0':pd.Series(['A','B','SECRET'],dtype='string'), 'elapsed_hours':[1.,2.,999.]})
    mats,_=ext.prepare(frame,pd.Index([0,1]),[pd.Index([2])],cfg,'gb')
    attacked=frame.copy();attacked.loc[2]=['OTHER',-999]
    mats2,_=ext.prepare(attacked,pd.Index([0,1]),[pd.Index([2])],cfg,'gb')
    np.testing.assert_array_equal(mats[0],mats2[0])
    native,cats=ext.prepare(frame,pd.Index([0,1]),[pd.Index([2])],cfg,'catboost')
    assert cats==['group_0'] and native[1].loc[2,'group_0']=='SECRET'


def test_budget_exact_equal_count_and_deterministic_ties():
    ids=pd.Index(['b','a','c','d']);opened=pd.Series(pd.to_datetime(['2020-01-01']*2+['2020-02-01']*2))
    out=ext.weekly_review([1,0,1,0],[.5]*4,opened,.10,ids)
    assert out['reviewed']==2 and out['captured']==1 and out['false_reviews']==1
    random=ext.random_review([1,0,1,0],opened,.10)
    assert random['reviewed']==out['reviewed'] and random['captured']==1
    # Sorting into a future week's inventory is intentionally only a diagnostic.
    assert out['recall']==.5


def test_calibration_requires_support_and_positive_slope():
    assert ext.calibrate(np.array([0,1]),np.array([.1,.9]),np.array([.2]))==(None,None)
    y=np.tile([0,1],30);p=np.tile([.1,.9],30)
    calibrated,meta=ext.calibrate(y,p,np.array([.1,.3,.7,.9]))
    assert np.all(np.diff(calibrated)>0) and meta['slope']>0
    calibrated,meta=ext.calibrate(y,1-p,np.array([.2,.8]))
    assert calibrated is None and meta['status']=='nonpositive_calibration_slope'


def test_native_catboost_unseen_categories_predict_without_test_labels():
    x=pd.DataFrame({'group':['A','B']*12,'age':np.arange(24,dtype=float)})
    m=ext.fit_model('catboost',{'iterations':5,'depth':2,'l2_leaf_reg':3},x,np.tile([0,1],12),['group'])
    p=m.predict_proba(pd.DataFrame({'group':['UNSEEN'],'age':[5.]}))[:,1]
    assert len(p)==1 and 0<=p[0]<=1


def test_partition_maturity_and_disjointness_before_fitting():
    n=100;opened=pd.Series(pd.date_range('2020-01-01',periods=n,freq='D'),index=[f'i{i}' for i in range(n)])
    facts=pd.DataFrame({'opened_at':opened,'resolution_hours':1.,'resolved_at':opened+pd.Timedelta(hours=1)})
    completed=opened+pd.Timedelta(hours=2)
    completed.iloc[5]=pd.Timestamp('2021-01-01')
    status=pd.DataFrame({'decision_at':opened,'open_supported':True},index=opened.index)
    parts,cuts=ext.partitions(facts,completed,status)
    assert 'i5' not in parts['development'] and 'i5' not in parts['train']
    ext.assert_partitions(parts,facts,completed,status,cuts)
    parts['test']=parts['test'].append(parts['train'][:1])
    with pytest.raises(AssertionError):ext.assert_partitions(parts,facts,completed,status,cuts)
