"""Prior correction must isolate cutoff-available probabilities from later labels."""
import copy
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import incidentlens_prior_shift as driver
import verify_incidentlens_prior_shift as verifier


def settings():
    return json.loads(driver.CONFIG.read_text())['em']


def test_known_binary_label_shift_recovers_prior_and_bayes_posteriors():
    q=np.r_[np.full(65,.8),np.full(35,.2)]
    estimated=driver.estimate_prior(q,.5,settings())
    assert estimated['status']=='ok'
    assert estimated['estimated_prior']==pytest.approx(.75,abs=2e-9)
    assert estimated['estimated_prior']==pytest.approx(verifier.scalar_optimum(q,.5,1e-6),abs=2e-9)
    corrected=driver.correction([.8,.2],.5,estimated['estimated_prior'])
    np.testing.assert_allclose(corrected,[.75*.8/(.75*.8+.25*.2),.75*.2/(.75*.2+.25*.8)],atol=2e-9)
    assert estimated['objective_change']>0 and estimated['fixed_point_residual']<=1e-10


def test_no_shift_is_identity_and_ordering_is_irrelevant():
    q=np.array([.2,.6]*50)
    a=driver.estimate_prior(q,.4,settings());b=driver.estimate_prior(q[::-1],.4,settings())
    assert a['status']=='ok' and a['estimated_prior']==pytest.approx(.4)
    assert a['estimated_prior']==pytest.approx(b['estimated_prior'],abs=1e-15)
    np.testing.assert_allclose(driver.correction(q,.4,a['estimated_prior']),q,atol=1e-15)


def test_flat_empty_boundary_and_nonconvergence_remain_explicit():
    assert driver.estimate_prior([.4]*30,.4,settings())['status']=='unidentifiable_reference'
    assert driver.estimate_prior([],.4,settings())['status']=='empty_reference'
    boundary=driver.estimate_prior([.9]*30,.5,settings())
    assert boundary['status']=='ok_boundary' and boundary['boundary']
    assert boundary['estimated_prior']==1-settings()['epsilon']
    limited=dict(settings(),max_iterations=1,tolerance=1e-30)
    failed=driver.estimate_prior([.8]*65+[.2]*35,.5,limited)
    assert failed['status']=='em_nonconverged' and failed['estimated_prior'] is None


@pytest.mark.parametrize('q,source,target', [([np.nan],.5,.7),([1.1],.5,.7),([[.3]],.5,.7),([.3],0,.7),([.3],.5,1.1)])
def test_invalid_forecasts_or_priors_rejected(q,source,target):
    with pytest.raises(ValueError):driver.correction(q,source,target)


def toy():
    ids=[f'c{i}' for i in range(40)];testids=[f't{i}' for i in range(12)]
    raw=np.r_[np.tile([.2,.8],15),np.full(10,.8)]
    labels=np.r_[np.tile([0,1],15),np.ones(10)].astype(int)
    cal=pd.DataFrame([dict(rule=rule,incident_id=ids[i],y=int(labels[i]),p=float(raw[i]))
                      for rule,n in [('terminal_observed',30),('horizon_witness',40)] for i in range(n)])
    z=driver.original.input_z(np.array([.2,.8]*6))
    pred=pd.DataFrame(dict(y=[0,1]*6,p=[.2,.8]*6,
                           p_cal_terminal_observed=expit(1.2*z-.2),
                           p_cal_horizon_witness=expit(1.2*z+.3)),index=testids)
    cases=pd.DataFrame(dict(eligible=True,first_observed_at=pd.Timestamp('2020-01-05'),
                            deadline_at=pd.Timestamp('2020-01-06'),label_available_at=pd.Timestamp('2020-01-07'),
                            y=np.r_[labels,pred.y]),index=ids+testids)
    meta=dict(train_cut='2020-01-01',calibration_end='2020-01-10',calibration={
        'terminal_observed':dict(ids=ids[:30],status='ok',slope=1.2,intercept=-.2),
        'horizon_witness':dict(ids=ids,status='ok',slope=1.2,intercept=.3)})
    return pred,cal,meta,cases


def test_estimate_cannot_depend_on_reference_or_future_test_labels():
    pred,cal,meta,cases=toy()
    a=driver.process(pred,cal,meta,cases,settings())
    otherpred=pred.copy();otherpred.y=1-otherpred.y
    othercal=cal.copy();othercases=cases.copy()
    selected=othercal.incident_id.isin([f'c{i}' for i in range(30,40)])
    othercal.loc[selected,'y']=0
    othercases.loc[[f'c{i}' for i in range(30,40)],'y']=0
    othercases.loc[otherpred.index,'y']=otherpred.y
    b=driver.process(otherpred,othercal,meta,othercases,settings())
    assert a[0]['known_reference_prior']!=b[0]['known_reference_prior']
    assert a[0]['em_estimated_prior']==b[0]['em_estimated_prior']
    np.testing.assert_array_equal(a[2]['terminal_corrected_em'],b[2]['terminal_corrected_em'])


@pytest.mark.parametrize('attack',['duplicate_test','duplicate_reference','future_evidence','future_deadline','early_arrival'])
def test_identity_and_cutoff_guards(attack):
    pred,cal,meta,cases=toy()
    if attack=='duplicate_test':pred=pd.concat([pred,pred.iloc[:1]])
    elif attack=='duplicate_reference':cal=pd.concat([cal,cal[cal.rule.eq('horizon_witness')].iloc[:1]])
    elif attack=='future_evidence':cases.loc['c0','label_available_at']=pd.Timestamp(meta['calibration_end'])
    elif attack=='future_deadline':cases.loc['c0','deadline_at']=pd.Timestamp(meta['calibration_end'])
    else:cases.loc['c0','first_observed_at']=pd.Timestamp('2019-12-31')
    with pytest.raises((AssertionError,ValueError)):driver.process(pred,cal,meta,cases,settings())


def test_source_failure_has_no_fallback_but_raw_remains():
    pred,cal,meta,cases=toy();meta['calibration']['terminal_observed']['status']='insufficient_calibration_support'
    record,statuses,probs,_,_,_=driver.process(pred,cal,meta,cases,settings())
    assert record['em_estimated_prior'] is None
    assert set(probs)=={'raw','witness'}
    assert all(statuses[name]=='source_map_insufficient_calibration_support' for name in driver.CORRECTED)


def build(folder,monkeypatch,dataset='uci',horizon=4,fold='f50'):
    p=json.loads(driver.CONFIG.read_text());p.update(datasets=[dataset],horizons=[horizon],folds=[fold],
                                                  expected_contexts=1,expected_metric_rows=6,expected_contrast_rows=8)
    config=folder/'toy_protocol.json';config.write_text(json.dumps(p))
    out=folder/'run'
    monkeypatch.setattr(sys,'argv',['run','--protocol',str(config),'--out',str(out)])
    driver.main();return out


@pytest.fixture(scope='module')
def one_context(tmp_path_factory):
    folder=tmp_path_factory.mktemp('prior-shift')
    with pytest.MonkeyPatch.context() as patch:return build(folder,patch)


def test_saved_context_independently_reconstructs(one_context):
    result=verifier.verify(one_context)
    assert result['all_checks_passed'] and result['metric_rows']==6 and result['contexts']==1


def test_all_unsupported_source_maps_verify_without_invented_probabilities(tmp_path,monkeypatch):
    out=build(tmp_path,monkeypatch,dataset='bpic2013',horizon=24,fold='f70')
    result=verifier.verify(out)
    assert result['estimated_failed']==1 and result['estimated_successful']==0
    assert set(pd.read_csv(next((out/'predictions').glob('*.csv.gz'))).columns)=={'incident_id','y','raw'}


@pytest.mark.parametrize('attack',['missing_metric','wrong_prior','wrong_probability','wrong_reference','wrong_ks','missing_source','changed_protocol','wrong_coordinate','wrong_source_slope'])
def test_rehashed_result_tampering_rejected(one_context,tmp_path,attack):
    out=tmp_path/'copy';shutil.copytree(one_context,out)
    if attack=='missing_metric':
        path=out/'metrics.csv';d=pd.read_csv(path).iloc[1:];d.to_csv(path,index=False)
    elif attack=='wrong_prior':
        path=out/'contexts.csv';d=pd.read_csv(path);d.loc[0,'em_estimated_prior']+=.01;d.to_csv(path,index=False)
    elif attack=='wrong_probability':
        path=next((out/'predictions').glob('*.csv.gz'));d=pd.read_csv(path);d.loc[0,'terminal_corrected_em']+=.01;d.to_csv(path,index=False)
    elif attack=='wrong_reference':
        path=next((out/'references').glob('*.csv.gz'));d=pd.read_csv(path);d.loc[0,'raw']+=.01;d.to_csv(path,index=False)
    elif attack=='wrong_ks':
        path=out/'conditional_score_checks.csv';d=pd.read_csv(path);d.loc[0,'ks_distance']+=.01;d.to_csv(path,index=False)
    elif attack=='wrong_coordinate':
        path=out/'metrics.csv';d=pd.read_csv(path);d.loc[0,'key']='helpdesk_f50_h4';d.to_csv(path,index=False)
    elif attack=='wrong_source_slope':
        path=out/'contexts.csv';d=pd.read_csv(path);d.loc[0,'source_slope']+=.01;d.to_csv(path,index=False)
    else:
        path=out/'manifest.json';m=json.loads(path.read_text())
        if attack=='missing_source':m['source_hashes'].pop('scripts/incidentlens_calibration_controls.py')
        else:m['protocol']['em']['max_iterations']=5
        path.write_text(json.dumps(m))
        (out/'STARTED.json').write_text(json.dumps(dict(manifest_sha256=driver.original.digest(path))))
    hashes=json.loads((out/'result_hashes.json').read_text())
    for name in hashes:hashes[name]=driver.original.digest(out/name)
    (out/'result_hashes.json').write_text(json.dumps(hashes))
    c=json.loads((out/'COMPLETE.json').read_text());c['result_hashes_sha256']=driver.original.digest(out/'result_hashes.json')
    (out/'COMPLETE.json').write_text(json.dumps(c))
    with pytest.raises(AssertionError):verifier.verify(out)


def test_no_overwrite_of_started_run(one_context,monkeypatch):
    monkeypatch.setattr(sys,'argv',['run','--out',str(one_context)])
    with pytest.raises(AssertionError):driver.main()


def test_rehashed_complete_dataset_coordinate_swap_rejected(tmp_path,monkeypatch):
    p=json.loads(driver.CONFIG.read_text());p.update(datasets=['uci','helpdesk'],horizons=[4],folds=['f50'],
                                                  expected_contexts=2,expected_metric_rows=12,expected_contrast_rows=16)
    config=tmp_path/'toy_protocol.json';config.write_text(json.dumps(p));out=tmp_path/'run'
    monkeypatch.setattr(sys,'argv',['run','--protocol',str(config),'--out',str(out)]);driver.main()
    assert verifier.verify(out)['all_checks_passed']
    for name in ['contexts','metrics','contrasts','conditional_score_checks']:
        path=out/f'{name}.csv';d=pd.read_csv(path);d['dataset']=d.dataset.map({'uci':'helpdesk','helpdesk':'uci'});d.to_csv(path,index=False)
    hashes=json.loads((out/'result_hashes.json').read_text())
    for name in hashes:hashes[name]=driver.original.digest(out/name)
    (out/'result_hashes.json').write_text(json.dumps(hashes))
    c=json.loads((out/'COMPLETE.json').read_text());c['result_hashes_sha256']=driver.original.digest(out/'result_hashes.json')
    (out/'COMPLETE.json').write_text(json.dumps(c))
    with pytest.raises(AssertionError,match='Context key/coordinate mismatch'):verifier.verify(out)
