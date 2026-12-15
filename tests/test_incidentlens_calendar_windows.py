"""Calendar isolation, boundary ties, explicit support and verifier attacks."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from incidentlens_calendar_windows import calendar_pools,calibrate,training_status
from verify_incidentlens_calendar_windows import require_keys,verify_map_record,verify_metric,verify_protocol_lock,verify_recorded_times
from incidentlens_calibration_controls import digest
from incidentlens_horizon import score_metrics


def cases_fixture():
    start=pd.Timestamp('2026-03-01')
    arrivals=[start-pd.Timedelta(days=d) for d in [40,29,28,14,7,1,0]]
    frame=pd.DataFrame({'first_observed_at':arrivals},index=list('abcdefg'))
    frame['decision_at']=frame.first_observed_at+pd.Timedelta(hours=1)
    frame['deadline_at']=frame.decision_at+pd.Timedelta(hours=4)
    frame['label_available_at']=frame.deadline_at+pd.Timedelta(hours=1)
    frame['first_terminal_at']=pd.NaT
    frame['last_record_at']=frame.label_available_at
    frame['eligible']=True;frame['y']=pd.Series([1]*7,index=frame.index,dtype='Int64')
    return start,frame


def test_exact_arrival_boundaries_and_shared_training_are_disjoint():
    start,cases=cases_fixture()
    cut,tr,te,p=calendar_pools(cases,start,start+pd.Timedelta(days=2))
    assert tr.tolist()==['a','b'] and te.tolist()==['g']
    assert p[(28,'horizon_witness')].tolist()==['c','d','e','f']
    assert p[(14,'horizon_witness')].tolist()==['d','e','f']
    assert p[(7,'horizon_witness')].tolist()==['e','f']
    assert cut==start-pd.Timedelta(days=28)


def test_strict_evidence_and_deadline_cutoffs_keep_early_negatives():
    start,cases=cases_fixture();cut=start-pd.Timedelta(days=28)
    cases.loc['a','label_available_at']=cut
    cases.loc['b','y']=0
    cases.loc['b','label_available_at']=cases.loc['b','decision_at']+pd.Timedelta(hours=1)
    cases.loc['b','first_terminal_at']=cases.loc['b','label_available_at']
    cases.loc['e','deadline_at']=start
    _,tr,_,p=calendar_pools(cases,start,start+pd.Timedelta(days=2))
    assert tr.tolist()==['b'] and 'e' not in p[(7,'horizon_witness')]


def test_unknown_labels_and_long_window_cannot_leak_into_training():
    start,cases=cases_fixture();cases.loc['b','y']=pd.NA
    _,tr,_,_=calendar_pools(cases,start,start+pd.Timedelta(days=2))
    assert tr.tolist()==['a']
    with pytest.raises(ValueError):
        calendar_pools(cases,start,start+pd.Timedelta(days=2),windows=[29])


def test_support_failures_are_explicit_without_fallback():
    assert training_status([0,1]*14)=='insufficient_training_support'
    assert training_status([1]*100)=='insufficient_training_support'
    p,m=calibrate([1]*100,np.full(100,.8),[.5])
    assert p is None and m['status']=='insufficient_calibration_support'


def test_map_fits_do_not_depend_on_test_score_or_label_distribution():
    z=np.linspace(.01,.99,80);y=(z>.5).astype(int)
    _,m=calibrate(y,z,[.1,.5,.9])
    _,a=calibrate(y,z,[1e-12,1-1e-12])
    assert m==a


def test_verifier_rejects_missing_grid_rows_and_forged_failure():
    with pytest.raises(AssertionError):
        require_keys(pd.DataFrame({'k':[1]}),['k'],[(1,),(2,)])
    p=np.linspace(.05,.95,80);y=(p>.5).astype(int)
    _,m=calibrate(y,p,[.5]);m['status']='insufficient_calibration_support'
    with pytest.raises(AssertionError):
        verify_map_record(y,p,[.5],m)


@pytest.mark.parametrize('field',['auroc','ap'])
def test_verifier_rejects_forged_ranking_metric(field):
    y=np.array([0,1,0,1]);p=np.array([.1,.8,.3,.6])
    row=pd.Series(dict(status='ok',**score_metrics(y,p)))
    verify_metric(row,y,p)
    row[field]=-123
    with pytest.raises(AssertionError):
        verify_metric(row,y,p)


@pytest.mark.parametrize('attack',['embedded_protocol','started_hash'])
def test_verifier_rejects_contradictory_protocol_lock(tmp_path,attack):
    protocol={'calibrator':{'C':1,'min_cases':30}}
    manifest={'protocol':protocol}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    (tmp_path/'STARTED.json').write_text(json.dumps({'manifest_sha256':digest(tmp_path/'manifest.json')}))
    verify_protocol_lock(tmp_path,manifest,protocol)
    if attack=='embedded_protocol':
        manifest={'protocol':{'calibrator':{'C':999,'min_cases':1}}}
        (tmp_path/'manifest.json').write_text(json.dumps(manifest))
        (tmp_path/'STARTED.json').write_text(json.dumps({'manifest_sha256':digest(tmp_path/'manifest.json')}))
    else:
        (tmp_path/'STARTED.json').write_text(json.dumps({'manifest_sha256':'0'*64}))
    with pytest.raises(AssertionError):
        verify_protocol_lock(tmp_path,manifest,protocol)


def test_recorded_times_accept_mixed_iso_precision_and_reject_shift():
    saved=pd.Series(['2022-08-31 06:43:57.123000','2022-08-31 06:43:57'])
    expected=[pd.Timestamp('2022-08-31 06:43:57.123'),pd.Timestamp('2022-08-31 06:43:57')]
    verify_recorded_times(saved,expected)
    expected[1]+=pd.Timedelta(seconds=1)
    with pytest.raises(AssertionError):
        verify_recorded_times(saved,expected)
