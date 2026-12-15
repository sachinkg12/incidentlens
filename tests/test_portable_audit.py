"""Adversarial input/clock/support/reconstruction tests for the portable audit."""
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning
from incidentlens import audit as a


@pytest.fixture
def inputs(tmp_path):
    return a.example(tmp_path/'inputs')


def edit_csv(path, action):
    frame = pd.read_csv(path); action(frame); frame.to_csv(path, index=False)


def test_worked_example_exposes_mixture_and_keeps_raw_baseline(inputs, tmp_path):
    out = tmp_path/'run'; report = a.write_audit(*inputs, out)
    metric = {x['variant']:x for x in report['metrics']}
    assert metric['raw']['brier'] == pytest.approx(.16, abs=1e-12)
    assert metric['sigmoid_terminal_observed']['brier'] > .30
    assert metric['sigmoid_horizon_witness']['brier'] == pytest.approx(.16, abs=.00002)
    assert report['calibration_cohorts'][1]['prevalence'] < .09
    assert report['calibration_cohorts'][2]['prevalence'] == .5
    pred = pd.read_csv(out/'predictions.csv')
    assert len(pred) == 240 and len(report['metrics']) == 8
    assert a.verify(out)['all_checks_passed']
    with pytest.raises(ValueError, match='overwrite'):
        a.write_audit(*inputs, out)


@pytest.mark.parametrize('attack', ['duplicate_score','duplicate_event','nan_score','margin','bad_terminal',
    'future_score','naive_clock','missing_registry','different_model','future_receipt','missing_timestamp'])
def test_malformed_or_leaking_inputs_fail_closed(inputs, attack):
    events, scores, protocol = inputs
    if attack == 'duplicate_score':
        p = pd.read_csv(scores); pd.concat([p,p.iloc[:1]]).to_csv(scores,index=False)
    elif attack == 'duplicate_event':
        p = pd.read_csv(events); pd.concat([p,p.iloc[:1]]).to_csv(events,index=False)
    elif attack in ['nan_score','margin','future_score','different_model','missing_registry']:
        field, value = {'nan_score':('score',np.nan),'margin':('score',1.2),
            'future_score':('score_available_at','2026-01-20T00:00:00Z'),
            'different_model':('model_id','test-trained'), 'missing_registry':('case_id','unregistered')}[attack]
        edit_csv(scores, lambda p:p.__setitem__(field,p[field].where(p.index != 0,value)))
    else:
        field, value = {'bad_terminal':('is_terminal',2),'naive_clock':('event_time','2026-01-01T00:00:00'),
            'future_receipt':('available_at','2026-01-20T00:00:00Z'), 'missing_timestamp':('available_at','')}[attack]
        edit_csv(events, lambda p:p.__setitem__(field,p[field].where(p.index != 0,value)))
    with pytest.raises((ValueError, TypeError)):
        a.read_inputs(*inputs)


@pytest.mark.parametrize('change', [dict(horizon_hours=0),dict(horizon_hours=float('nan')),
    dict(model_trained_until='2026-01-05T00:00:00Z'),dict(test_end='2026-01-09T00:00:00Z'),
    dict(availability_provenance='trusted-because-I-say-so'),dict(typo=1),dict(training_prevalence=2)])
def test_invalid_protocols_and_training_overlap_rejected(inputs, change):
    p = json.loads(inputs[2].read_text()); p.update(change); inputs[2].write_text(json.dumps(p))
    with pytest.raises(ValueError):
        a.read_inputs(*inputs)


def clock_case(inputs, rows, decision='2026-01-08T12:00:00Z'):
    e = pd.DataFrame([dict(case_id='C',event_id=str(i), event_time=t, available_at=r,is_terminal=b)
                      for i,(t,r,b) in enumerate(rows)])
    s = pd.DataFrame([dict(case_id='C', decision_at=decision, score_available_at=decision,
                          score=.6, model_id='frozen-example')])
    e.to_csv(inputs[0],index=False); s.to_csv(inputs[1],index=False)
    return a.audit(*a.read_inputs(*inputs))


def test_backdated_terminal_cannot_retroactively_change_receipt_endpoint(inputs):
    report, cases, _ = clock_case(inputs,[
        ('2026-01-08T11:00:00Z','2026-01-08T11:00:00Z',0),
        ('2026-01-08T17:00:00Z','2026-01-08T17:00:00Z',0),
        ('2026-01-08T13:00:00Z','2026-01-11T00:00:00Z',1)])
    row = cases.iloc[0]
    assert row.y == 1 and row.admit_horizon_witness and not row.admit_terminal_observed
    assert report['evidence_timing']['delayed_records'] == 1


def test_terminal_receipt_tied_to_deadline_is_negative(inputs):
    _, cases, _ = clock_case(inputs,[
        ('2026-01-08T11:00:00Z','2026-01-08T11:00:00Z',0),
        ('2026-01-08T16:00:00Z','2026-01-08T16:00:00Z',1)])
    assert cases.iloc[0].y == 0 and cases.iloc[0].admit_horizon_witness


def test_terminal_at_decision_is_not_an_eligible_forecast(inputs):
    _, cases, _ = clock_case(inputs,[
        ('2026-01-08T11:00:00Z','2026-01-08T11:00:00Z',0),
        ('2026-01-08T12:00:00Z','2026-01-08T12:00:00Z',1)])
    assert cases.iloc[0].reason == 'terminal_at_or_before_decision'


def test_unknown_is_never_zero_and_test_all_unknown_is_valid(inputs):
    report, cases, predictions = clock_case(inputs,[
        ('2026-01-11T11:00:00Z','2026-01-11T11:00:00Z',0)],'2026-01-11T12:00:00Z')
    assert pd.isna(cases.iloc[0].y) and cases.iloc[0].reason == 'unknown_followup'
    assert report['test']['known_evaluated'] == 0 and len(predictions) == 0
    assert len(report['metrics']) == 8 and len(report['contrasts']) == 2
    assert all(row['brier'] is None for row in report['metrics'])


def test_cutoff_tie_evidence_excluded_but_early_negative_is_allowed(inputs):
    _, cases, _ = clock_case(inputs,[
        ('2026-01-08T11:00:00Z','2026-01-08T11:00:00Z',0),
        ('2026-01-10T00:00:00Z','2026-01-10T00:00:00Z',0)])
    assert cases.iloc[0].reason == 'evidence_not_before_cutoff'
    _, cases, _ = clock_case(inputs,[
        ('2026-01-08T11:00:00Z','2026-01-08T11:00:00Z',0),
        ('2026-01-08T13:00:00Z','2026-01-08T13:00:00Z',1)])
    assert cases.iloc[0].evidence_at < cases.iloc[0].deadline_at
    assert cases.iloc[0].admit_horizon_witness


def test_nonpositive_single_class_and_nonconverged_maps_are_explicit(monkeypatch):
    assert a.sigmoid_map(np.zeros(40),np.full(40,.5),np.array([.5]))[1]['status'] == 'insufficient_calibration_support'
    y = np.tile([0,1],40); p = np.where(y,.1,.9)
    assert a.sigmoid_map(y,p,np.array([.5]))[1]['status'] == 'nonpositive_calibration_slope'
    original = a.LogisticRegression.fit
    def warning(self,*args,**kwargs):
        fit = original(self,*args,**kwargs)
        warnings.warn('forced adversarial convergence failure',ConvergenceWarning)
        return fit
    monkeypatch.setattr(a.LogisticRegression,'fit',warning)
    prediction, meta = a.sigmoid_map(y,1-p,np.array([.5]))
    assert prediction is None and meta['status'] == 'calibration_nonconverged'


def test_all_unsupported_still_persists_full_grid_and_verifies(inputs,tmp_path):
    p = pd.read_csv(inputs[1]); p = p.iloc[[0,240]]; p.to_csv(inputs[1],index=False)
    out = tmp_path/'run'; report = a.write_audit(*inputs,out)
    assert len(report['metrics']) == 8 and len(report['maps']) == 3
    assert all(r['status']=='insufficient_calibration_support' for r in report['maps'].values())
    assert a.verify(out)['all_checks_passed']


@pytest.mark.parametrize('attack',['delete_file','change_score','delete_metric_and_rehash','add_file','change_ids_and_rehash'])
def test_tampering_is_rejected_even_with_adjusted_manifest(inputs,tmp_path,attack):
    out = tmp_path/'run'; a.write_audit(*inputs,out)
    manifest = json.loads((out/'manifest.json').read_text())
    if attack == 'delete_file':
        (out/'metrics.csv').unlink(); del manifest['files']['metrics.csv']
    elif attack == 'change_score':
        edit_csv(out/'inputs/scores.csv',lambda p:p.__setitem__('score',.99))
    elif attack == 'delete_metric_and_rehash':
        p = pd.read_csv(out/'metrics.csv'); p.iloc[1:].to_csv(out/'metrics.csv',index=False)
        manifest['files']['metrics.csv'] = a.digest(out/'metrics.csv')
    elif attack == 'change_ids_and_rehash':
        report = json.loads((out/'audit.json').read_text()); report['test']['case_ids'].pop()
        (out/'audit.json').write_text(a.json_text(report)); manifest['files']['audit.json'] = a.digest(out/'audit.json')
    else:
        (out/'unexpected.txt').write_text('bad'); manifest['files']['unexpected.txt'] = a.digest(out/'unexpected.txt')
    (out/'manifest.json').write_text(a.json_text(manifest))
    with pytest.raises(ValueError):
        a.verify(out)
