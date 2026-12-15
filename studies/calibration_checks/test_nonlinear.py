"""Small generated checks and deliberate corruption; no main-grid outcome tuning."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import nonlinear_stream as driver
import verify_nonlinear as verifier
from incidentlens.evaluation.provenance import digest_file,write_json_atomic


def protocol(n_calibration=120):
    p=json.loads(driver.CONFIG.read_text())
    p.update(n_calibration=n_calibration,n_test=120,positive_delay_days=[14],
             followup_mean_hours=[48],nonterminal_drop=[.75],seeds=[2026121400],expected_contexts=1)
    return p


def generated():
    p=protocol(); spec=next(driver.settings(p))
    c=driver.generate(p,spec); e=driver.original.event_rows(c,p)
    o=driver.original.reconstruct_with_study(e,c,p).reindex(c.index)
    return p,c,e,o


def add_observed(c,o):
    c=c.copy();c['observed_y']=o.y.fillna(-1).to_numpy(int)
    for source,target in [('first_terminal_at','observed_terminal_sec'),('witness_at','observed_witness_sec'),('label_available_at','observed_available_sec')]:
        c[target]=(o[source]-driver.ORIGIN).dt.total_seconds().fillna(verifier.MISSING).to_numpy(np.int64)
    return c


def test_nonlinear_truth_is_monotone_nonaffine_on_unclipped_raw_logits():
    p=protocol();x=np.array([-2.,-1.,0.,1.,2.])
    truth=driver.nonlinear_probability(x,p)
    raw=driver.original.fixed_score(x)
    assert np.all(np.diff(truth)>0) and np.all((raw>1e-6)&(raw<1-1e-6))
    log_truth=np.log(truth/(1-truth));log_raw=np.log(raw/(1-raw))
    local_slopes=np.diff(log_truth)/np.diff(log_raw)
    assert np.max(local_slopes)-np.min(local_slopes)>.5
    np.testing.assert_allclose(truth,1/(1+np.exp(-(x+1.5*np.tanh(2*x)))),rtol=1e-13)


def test_adapter_reconstructs_every_outcome_dependent_record_field():
    p,c,e,o=generated();spec=next(driver.settings(p))
    verifier.independent_truth(c,spec['regime'],14,48,.75,spec['seed'],p)
    verifier.independent_observation(add_observed(c,o),e,p)
    original=driver.original.generate(p,spec)
    assert np.any(original.y_true != c.y_true), 'Toy check must exercise changed outcomes'
    for col in ['x','p_raw','arrival_sec','decision_sec','deadline_sec','followup_sec','terminal_kept','admin_kept']:
        assert np.array_equal(original[col],c[col]),col
    assert c.terminal_sec.gt(c.decision_sec).all()
    assert np.array_equal(c.y_true,c.terminal_sec.gt(c.deadline_sec).astype(int))
    assert c.loc[c.y_true.eq(0),'terminal_sec'].lt(c.loc[c.y_true.eq(0),'deadline_sec']).all()


def test_export_censoring_retains_unknowns_and_first_records():
    p,c,e,o=generated();known=o.y.notna()
    assert np.array_equal(o.loc[known,'y'].to_numpy(int),c.loc[known,'y_true'])
    assert (c.split.eq('test')&~known).any()
    assert c.terminal_sec.gt(p['observation_export_end_days']*86400).any()
    assert e.time_sec.le(p['observation_export_end_days']*86400).all()
    assert set(e[e.event_kind.eq('First')].incident_id)==set(c.index)


def test_common_random_numbers_leave_truth_and_scores_shared_across_recording_cells():
    p=protocol();s=next(driver.settings(p));a=driver.generate(p,s)
    b=driver.generate(p,dict(s,delay_days=2,wait_hours=2,drop=0))
    for col in ['x','p_raw','p_true','y_true','arrival_sec','decision_sec','deadline_sec']:
        assert np.array_equal(a[col],b[col]),col
    assert not np.array_equal(a.terminal_sec,b.terminal_sec)


@pytest.mark.parametrize('change,rule,expected',[
    ({},'horizon_witness',True), ({'deadline_at':0},'horizon_witness',False),
    ({'label_available_at':0},'horizon_witness',False), ({'eligible':False},'horizon_witness',False),
    ({'y':None},'horizon_witness',False), ({'first_terminal_at':0},'terminal_observed',False),
    ({'last_record_at':0},'trace_complete',False), ({'last_record_at':-1},'trace_complete',True)])
def test_strict_deadline_evidence_terminal_and_last_record_boundaries(change,rule,expected):
    values=dict(eligible=True,y=1,deadline_at=-1,label_available_at=-1,first_terminal_at=-1,last_record_at=1)
    values.update(change)
    for name in ['deadline_at','label_available_at','first_terminal_at','last_record_at']:
        values[name]=driver.ORIGIN+pd.Timedelta(seconds=values[name])
    f=pd.DataFrame([values])
    assert bool(driver.h.available_mask(f,driver.ORIGIN,rule).iloc[0])==expected


@pytest.mark.parametrize('terminal_offset,expected_y,eligible',[(0,0,True),(1,1,True),(-86400,0,False)])
def test_terminal_at_deadline_and_at_decision_have_exact_semantics(terminal_offset,expected_y,eligible):
    p=protocol();arrival=-100000;deadline=arrival+3600+86400
    c=pd.DataFrame({'arrival_sec':[arrival]},index=pd.Index(['c00000'],name='incident_id'))
    times=[arrival,deadline+terminal_offset]
    e=pd.DataFrame(dict(incident_id=['c00000']*2,time_sec=times,event_kind=['First','Terminal'],event_idx=[0,1]))
    o=driver.original.reconstruct_with_study(e,c,p).iloc[0]
    assert o.y==expected_y and bool(o.eligible)==eligible


def test_expected_loss_identity_and_selected_subset_nulls():
    y=np.array([0,1]);p=np.array([.4,.6]);truth=np.array([.2,.8])
    m=driver.original.prediction_metrics(y,p,truth)
    assert np.isclose(m['expected_brier_true'],.20) and np.isclose(m['probability_mse'],.04)
    assert np.isclose(m['expected_brier_true']-m['probability_mse'],np.mean(truth*(1-truth)))
    m=driver.original.prediction_metrics(y,p,truth,y,all_truth=False)
    assert m['expected_brier_true'] is None and m['probability_mse'] is None


def test_unsupported_and_rejected_sigmoids_have_no_fallback():
    raw=np.linspace(.01,.99,60)
    for y,p in [(np.arange(29)%2,raw[:29]),(np.zeros(60),raw)]:
        pred,meta=driver.h.sigmoid(y,p,raw)
        assert pred is None and meta['status']=='insufficient_calibration_support'
    pred,meta=driver.h.sigmoid((raw<.5).astype(int),raw,raw)
    assert pred is None and meta['status']=='nonpositive_calibration_slope'


def test_independent_truth_rejects_joint_label_terminal_and_probability_forgery():
    p,c,e,o=generated();s=next(driver.settings(p));first=c.index[0]
    c.loc[first,'y_true']=1-c.loc[first,'y_true']
    c.loc[first,'terminal_sec']=c.loc[first,'deadline_sec']+(100 if c.loc[first,'y_true'] else -100)
    c.loc[first,'p_true']=1-c.loc[first,'p_true']
    with pytest.raises(AssertionError):
        verifier.independent_truth(c,s['regime'],14,48,.75,s['seed'],p)


def test_independent_observation_rejects_reordered_and_changed_events():
    p,c,e,o=generated();c=add_observed(c,o)
    changed=e.iloc[::-1].reset_index(drop=True)
    changed['event_idx']=changed.groupby('incident_id',sort=False).cumcount()
    with pytest.raises(AssertionError):verifier.independent_observation(c,changed,p)
    changed=e.copy();changed.loc[0,'event_kind']='Administrative'
    with pytest.raises(AssertionError):verifier.independent_observation(c,changed,p)


@pytest.mark.parametrize('n_calibration',[10,120])
def test_full_toy_run_verifies_locks_failures_summaries_and_corruptions(tmp_path,monkeypatch,n_calibration):
    p=protocol(n_calibration);config=tmp_path/'protocol.json';write_json_atomic(config,p)
    monkeypatch.setattr(verifier,'CONFIG',config)
    out=tmp_path/'run';manifest=driver.create_run(out,p,config);driver.run(out,p)
    with pytest.raises(ValueError):driver.create_run(out,p,config)
    verifier.verify(out);driver.summarize(out,p);verifier.verify_summary(out)
    with pytest.raises(AssertionError):driver.summarize(out,p)
    m=deepcopy(manifest);m['_actual_manifest_sha256']=digest_file(out/'manifest.json')
    started=json.loads((out/'STARTED.json').read_text())
    verifier.check_protocol(m,started)
    for mutation in ['protocol','sources','runtime']:
        forged=deepcopy(m)
        if mutation=='protocol':forged['protocol']['truth_tanh_coefficient']=0
        elif mutation=='sources':forged['sources']={}
        else:forged['runtime']['source_hashes']={}
        with pytest.raises(AssertionError):verifier.check_protocol(forged,started)
    with pytest.raises(AssertionError):verifier.check_protocol(m,dict(manifest_sha256='bad'))
    # Alter a numerical result and update its hash: independent arithmetic must fail.
    for suffix,column,value in [('predictions.csv.gz','p_oracle_probability',.99),('cases.csv.gz','p_true',.99)]:
        path=next((out/'streams').glob('*.'+suffix));before=path.read_bytes()
        frame=pd.read_csv(path);frame[column]=value;frame.to_csv(path,index=False,compression='gzip')
        hashes=json.loads((out/'result_hashes.json').read_text());saved=deepcopy(hashes)
        hashes[str(path.relative_to(out))]=digest_file(path);write_json_atomic(out/'result_hashes.json',hashes)
        with pytest.raises(AssertionError):verifier.verify(out)
        path.write_bytes(before);write_json_atomic(out/'result_hashes.json',saved)
    path=next((out/'streams').glob('*.maps.json'));before=path.read_bytes();maps=json.loads(path.read_text())
    maps['horizon_witness']['ids'].append('t00000');write_json_atomic(path,maps)
    hashes=json.loads((out/'result_hashes.json').read_text());saved=deepcopy(hashes)
    hashes[str(path.relative_to(out))]=digest_file(path);write_json_atomic(out/'result_hashes.json',hashes)
    with pytest.raises(AssertionError):verifier.verify(out)
    path.write_bytes(before);write_json_atomic(out/'result_hashes.json',saved)
    path=out/'metrics.csv';before=path.read_bytes();frame=pd.read_csv(path);frame.loc[0,'expected_brier_true']=.999;frame.to_csv(path,index=False)
    hashes=json.loads((out/'result_hashes.json').read_text());saved=deepcopy(hashes);hashes['metrics.csv']=digest_file(path);write_json_atomic(out/'result_hashes.json',hashes)
    with pytest.raises(AssertionError):verifier.verify(out)
    path.write_bytes(before);write_json_atomic(out/'result_hashes.json',saved)
    # Alter an export and its reported hash: summary recomputation must fail.
    path=out/'factor_metrics.csv';frame=pd.read_csv(path);frame.loc[0,'mean']=.999;frame.to_csv(path,index=False)
    summary=json.loads((out/'summary.json').read_text());summary['outputs'][path.name]=digest_file(path)
    write_json_atomic(out/'summary.json',summary)
    with pytest.raises(AssertionError):verifier.verify_summary(out)


def test_grid_checks_reject_missing_relabelled_and_duplicate_rows():
    frame=pd.DataFrame({'key':['a'],'regime':['stationary_delays']})
    verifier.exact(frame,['key','regime'],[('a','stationary_delays')])
    for changed in [frame.iloc[:0],frame.assign(regime='fully_matured'),pd.concat([frame,frame])]:
        with pytest.raises(AssertionError):verifier.exact(changed,['key','regime'],[('a','stationary_delays')])
