"""Adversarial tests of horizon label proof, not only final prediction values."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import incidentlens_horizon as h
from incidentlens.data.loader import RawIncidentEventLog


@pytest.fixture
def raw():
    start=pd.Timestamp('2020-01-01');rows=[]
    histories={'positive':[(0,'New'),(5,'Active'),(100,'Resolved')],
        'negative':[(0,'New'),(3,'Resolved'),(100,'Closed')],
        'unknown':[(0,'New'),(2,'Active')],
        'at_decision':[(0,'New'),(1,'Resolved')],
        'at_horizon':[(0,'New'),(5,'Resolved')]}
    for iid,events in histories.items():
        for i,(hours,state) in enumerate(events):
            rows.append(dict(incident_id=iid,event_idx=i,sys_updated_at=start+pd.Timedelta(hours=hours),
                opened_at=start,incident_state=state,assignment_group='G',sys_mod_count=i,
                resolved_at=pd.Timestamp('2099-01-01'),closed_at=pd.Timestamp('2099-01-02')))
    ev=pd.DataFrame(rows)
    return RawIncidentEventLog(ev,'toy','toy',{},len(histories),len(ev))


def test_positive_label_known_before_case_completes(raw):
    cases=h.observed_cases(raw,['Resolved','Closed'],4)
    cut=pd.Timestamp('2020-01-01 06:00')
    assert cases.loc['positive','y']==1
    assert cases.loc['positive','label_available_at']==pd.Timestamp('2020-01-01 05:00')
    assert h.available_mask(cases,cut,'horizon_witness')['positive']
    assert not h.available_mask(cases,cut,'terminal_observed')['positive']
    assert not h.available_mask(cases,cut,'trace_complete')['positive']


def test_negative_terminal_known_without_late_closure(raw):
    cases=h.observed_cases(raw,['Resolved','Closed'],4);cut=pd.Timestamp('2020-01-01 06:00')
    assert cases.loc['negative','y']==0
    assert h.available_mask(cases,cut,'terminal_observed')['negative']
    assert h.available_mask(cases,cut,'horizon_witness')['negative']
    assert not h.available_mask(cases,cut,'trace_complete')['negative']


def test_absent_followup_is_unknown_not_negative(raw):
    cases=h.observed_cases(raw,['Resolved','Closed'],4)
    assert pd.isna(cases.loc['unknown','y'])
    assert pd.isna(cases.loc['unknown','label_available_at'])
    assert not h.available_mask(cases,pd.Timestamp('2030-01-01'),'horizon_witness')['unknown']


def test_terminal_ties_and_equal_followup_guard(raw):
    cases=h.observed_cases(raw,['Resolved','Closed'],4)
    assert not cases.loc['at_decision','eligible']
    assert cases.loc['at_horizon','y']==0
    for rule in h.RULES:
        # A known early negative does not get a shorter observation window.
        assert not h.available_mask(cases,pd.Timestamp('2020-01-01 04:00'),rule)['negative']
        assert not h.available_mask(cases,pd.Timestamp('2020-01-01 05:00'),rule)['at_horizon']


def test_operational_masks_invariant_to_future_truncation(raw):
    cut=pd.Timestamp('2020-01-01 06:00')
    all_cases=h.observed_cases(raw,['Resolved','Closed'],4)
    bounded=h.observed_cases(h.replace(raw,events=raw.events[raw.events.sys_updated_at.lt(cut)].copy()),['Resolved','Closed'],4)
    for rule in ['terminal_observed','horizon_witness']:
        a=h.available_mask(all_cases,cut,rule);b=h.available_mask(bounded,cut,rule)
        pd.testing.assert_series_equal(a,b)
        pd.testing.assert_series_equal(all_cases.loc[a,'y'],bounded.loc[b,'y'])


def test_user_endpoints_cannot_change_labels_eligibility_or_features(raw):
    cfg=yaml.safe_load((h.ROOT/'configs/experiment_default.yaml').read_text())
    cases=h.observed_cases(raw,['Resolved','Closed'],4)
    frame=h.snapshot(raw,cases,cfg,'uci')
    attacked=raw.events.copy();attacked['resolved_at']=pd.Timestamp('1900-01-01');attacked['closed_at']=pd.NaT
    altered=h.replace(raw,events=attacked)
    after=h.observed_cases(altered,['Resolved','Closed'],4)
    pd.testing.assert_frame_equal(cases,after)
    pd.testing.assert_frame_equal(frame,h.snapshot(altered,after,cfg,'uci'))


def test_future_covariates_cannot_change_prediction_features(raw):
    cfg=yaml.safe_load((h.ROOT/'configs/experiment_default.yaml').read_text());cases=h.observed_cases(raw,['Resolved','Closed'],4)
    frame=h.snapshot(raw,cases,cfg,'uci')
    ev=raw.events.copy();future=ev.sys_updated_at.gt(ev.incident_id.map(cases.decision_at))
    ev.loc[future,'assignment_group']='SECRET';ev.loc[future,'sys_mod_count']=999999
    pd.testing.assert_frame_equal(frame,h.snapshot(h.replace(raw,events=ev),cases,cfg,'uci'))


def test_maturity_sets_nested_without_oracle_positive_labels(raw):
    cases=h.observed_cases(raw,['Resolved','Closed'],4);cut=pd.Timestamp('2020-01-01 06:00')
    a,b,c=[h.available_mask(cases,cut,rule) for rule in h.RULES]
    assert not (a&~b).any() and not (b&~c).any()
    assert cases.loc[c,'label_available_at'].lt(cut).all()


def test_frozen_external_and_helpdesk_endpoint_definitions():
    import json
    protocol=json.loads(h.PROTOCOL.read_text())
    for ds in ['uci','bpic2013','bpic2014','helpdesk','bpic2012']:
        path=h.ROOT/(h.CONFIGS[ds] if ds in h.CONFIGS else 'configs/dataset_bpic2012.yaml')
        cfg=yaml.safe_load(path.read_text())
        assert set(cfg['analysis']['terminal_states'])==set(protocol['terminal_states'][ds])
